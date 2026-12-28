"""Acquire aligned real heights for the reviewed geographic incident family.

Uses IGN/CNIG WCS in Spain and Copernicus GLO-30 DSM outside Spain. Rasterio
is optional until DSM acquisition is requested; gaps are rejected, never filled.

The IGN heights are downloaded on the service's own 25 m grid and read here at every
cell centre (D-113). Asking the service for one value per 100 m cell returns heights
from points up to about 100 m away.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import numpy as np

from .cems_catalog import ACTIVATIONS
from .environment_family import WCS_BASE, _assert_family_grids, _read_dem, terrain_filename
from .geographic_split import load_geographic_split
from .geodesy import utm_to_wgs84, wgs84_to_utm
from .landscape import read_ascii_grid, sample_points
from .geographic_family import validate_manifest_counts
from .policy_artifact import check_new_directory, read_json_object, staged_directory

NATIVE_COVERAGE, NATIVE_CRS, NATIVE_ZONE, NATIVE_STEP_M = 'Elevacion25830_25', 'EPSG:25830', 30, 25


def native_cell_centres(grid) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of every cell centre in the CRS of the IGN grid; row 0 is the southern row."""
    rows,cols,size,x0,y0,crs=grid
    xs,ys=np.meshgrid(x0+(np.arange(cols)+.5)*size,y0+(np.arange(rows)+.5)*size)
    if crs==NATIVE_CRS:
        return xs,ys
    zone=int(crs[-2:])
    points=[wgs84_to_utm(*utm_to_wgs84(x,y,zone=zone),zone=NATIVE_ZONE) for x,y in zip(xs.flat,ys.flat)]
    east,north=np.array(points).T
    return east.reshape(xs.shape),north.reshape(ys.shape)


def native_dem_url(xs: np.ndarray, ys: np.ndarray) -> str:
    """Request for the unresampled IGN heights around the given points."""
    def subset(axis,values):
        low=math.floor(values.min()/NATIVE_STEP_M-3)*NATIVE_STEP_M
        high=math.ceil(values.max()/NATIVE_STEP_M+3)*NATIVE_STEP_M
        return ('SUBSET',f'{axis}({low},{high})')
    return WCS_BASE+'?'+urlencode([('SERVICE','WCS'),('VERSION','2.0.1'),('REQUEST','GetCoverage'),
        ('COVERAGEID',NATIVE_COVERAGE),('FORMAT','application/asc'),subset('x',xs),subset('y',ys)])


def dsm_tiles(grid) -> list[str]:
    """Names of the one-degree GLO-30 tiles that the grid touches, the one of its centre first."""
    rows,cols,size,x0,y0,crs=grid
    zone=int(crs[-2:])
    found=[]
    for across,up in ((.5,.5),(0,0),(0,1),(1,0),(1,1)):
        lon,lat=utm_to_wgs84(x0+across*cols*size,y0+up*rows*size,zone=zone)
        tx,ty=math.floor(lon),math.floor(lat)
        tile=f'Copernicus_DSM_COG_10_{"N" if ty>=0 else "S"}{abs(ty):02d}_00_{"E" if tx>=0 else "W"}{abs(tx):03d}_00_DEM'
        if tile not in found:
            found.append(tile)
    return found


def _write_aligned(path: Path, grid, heights: np.ndarray) -> None:
    rows,cols,size,x0,y0,_=grid
    lines=[f'ncols {cols}',f'nrows {rows}',f'xllcorner {x0}',f'yllcorner {y0}',f'cellsize {size}']
    lines.extend(' '.join(f'{v:.2f}' for v in row) for row in heights[::-1])
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


def acquire_terrain(scenarios_dir: Path, output_dir: Path, activations=None) -> dict:
    """Acquire terrain for every incident in the family, or only ``activations`` when given."""
    check_new_directory(output_dir, ValueError)
    manifest_path = scenarios_dir / 'manifest.json'
    if manifest_path.exists():
        validate_manifest_counts(read_json_object(manifest_path), manifest_path)
    scenarios=[]
    for split in ('development','validation','reserved'):
        scenarios.extend(load_geographic_split(split,scenarios_dir))
    present=sorted({s['activation_id'] for s in scenarios})
    if activations is not None:
        missing=set(activations)-set(present)
        if missing:
            raise ValueError('activations absent from family: '+', '.join(sorted(missing)))
        present=[a for a in present if a in activations]
    groups={a:[s for s in scenarios if s['activation_id']==a] for a in present}
    if not groups:
        raise ValueError(f"{scenarios_dir}: no incidents selected")
    with staged_directory(output_dir) as stage:
        return _acquire_crops(groups, stage)


def _acquire_crops(groups, output_dir: Path) -> dict:
    sources={}
    for activation, group in groups.items():
        grid=_assert_family_grids(group,activation)
        rows,cols,size,x0,y0,crs=grid
        path=output_dir/terrain_filename(activation)
        if ACTIVATIONS[activation]['country']=='Spain':
            xs,ys=native_cell_centres(grid)
            url=native_dem_url(xs,ys)
            native_path=path.with_name(path.stem+'-native.asc')
            try:
                subprocess.run(['curl', '--fail', '--silent', '--show-error', '--max-time', '50', url, '-o', str(native_path)],
                               check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"{native_path.name}: download failed: {exc.stderr or f'curl exited {exc.returncode}'}") from exc
            native=read_ascii_grid(native_path)
            if abs(native[3]-NATIVE_STEP_M)>1e-6:
                raise ValueError(f'IGN WCS returned {native[3]} m cells instead of {NATIVE_STEP_M} m')
            _write_aligned(path,grid,sample_points(native,xs,ys))
            source={'provider':'IGN/CNIG','dataset':NATIVE_COVERAGE,'native_resolution_m':NATIVE_STEP_M,
                    'vertical_reference':'orthometric','acquisition_epoch':None,'url':url,
                    'source_footprint':'unknown; encoded gaps are rejected',
                    'native_file':native_path.name,'native_sha256':sha256(native_path.read_bytes()).hexdigest(),
                    'native_crs':NATIVE_CRS,
                    'resampling':'bilinear at cell centres from the native grid','surface':'terrain',
                    'license_url':'https://www.ign.es/web/ign/portal/politica-datos'}
        else:
            import rasterio
            from rasterio.vrt import WarpedVRT
            from rasterio.enums import Resampling
            from rasterio.transform import Affine
            tiles=dsm_tiles(grid)
            urls=[f'https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif' for tile in tiles]
            values=np.ma.masked_all((rows,cols),dtype='float32')
            with rasterio.Env(GDAL_HTTP_TIMEOUT='50', GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'):
                for url in urls:
                    with rasterio.open(url) as ds:
                        with WarpedVRT(ds,crs=crs,transform=Affine(size,0,x0,0,-size,y0+rows*size),
                                       width=cols,height=rows,resampling=Resampling.nearest,
                                       nodata=-9999,src_nodata=ds.nodata) as vrt:
                            part=vrt.read(1,masked=True)
                    values=np.ma.where(np.ma.getmaskarray(values),part,values)
            if np.ma.getmaskarray(values).any() or not np.isfinite(values).all():
                raise ValueError(f'{activation}: Copernicus DSM crop has uncovered or invalid cells')
            lines=[f'ncols {cols}',f'nrows {rows}',f'xllcorner {x0}',f'yllcorner {y0}',f'cellsize {size}']
            lines.extend(' '.join(f'{v:.6f}' for v in row) for row in values)
            path.write_text('\n'.join(lines)+'\n',encoding='ascii')
            source={'provider':'Copernicus DEM','dataset':'GLO-30 Public DSM','native_resolution_m':30,
                    'vertical_reference':'EGM2008 orthometric','acquisition_epoch':'2011–2015 main acquisition; edited dataset',
                    'url':' '.join(urls),'tile':' '.join(tiles),'source_footprint':'complete crop checked by raster mask',
                    'resampling':'nearest-neighbor','surface':'DSM includes vegetation and buildings',
                    'license_url':'https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM',
                    'attribution':'produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved'}
        source.update(raw_sha256=sha256(path.read_bytes()).hexdigest(),crs=crs,
                      crs_assertion='recorded from acquisition request/target reprojection',
                      retrieved_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z'))
        _read_dem(path,grid,activation,source)
        sources[activation]=source
        print(f'{activation}: {source["dataset"]} {rows}×{cols}',flush=True)
    if sources:
        manifest={**sources,'schema_version':'nightjar-terrain-sources-0.1','seed':None,
                  'units':{'coordinates':'m','elevation':'m'},
                  'created_at_utc':datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')}
        (output_dir/'sources.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    return sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenarios-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--activations',nargs='+',help='Acquire only these incidents (default: all in the family)')
    a = p.parse_args()
    try:
        acquire_terrain(a.scenarios_dir, a.output_dir, a.activations)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        p.error(f"{a.scenarios_dir}: {exc}")

if __name__=='__main__':main()
