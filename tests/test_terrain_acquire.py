from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse
from pandion.cems_catalog import ACTIVATIONS
from pandion.environment_family import _assert_family_grids, _read_dem, terrain_filename
from pandion.geodesy import utm_to_wgs84, wgs84_to_utm
from pandion.terrain_acquire import acquire_terrain


class TerrainAcquireTests(unittest.TestCase):
    def scenario(self):
        return {'activation_id':'EMSR578','crs':{'code':'EPSG:25831'},
                'grid':{'rows':2,'cols':2,'cell_size_m':100,'origin_utm_easting_m':331136.44,'origin_utm_northing_m':4642171.57}}

    @staticmethod
    def height(x,y):
        return 500+(x-300000)*.03+(y-4600000)*.01  # a plane, which bilinear sampling reproduces exactly

    def fetch(self,urls=None,gap=False,crop=0):
        """Stand-in for the WCS: heights of the plane at the native 25 m cell centres of the request."""
        def run(command, check, **_kwargs):
            self.assertTrue(check)
            query=parse_qs(urlparse(command[-3]).query)
            self.assertEqual(query['COVERAGEID'],['Elevacion25830_25'])
            self.assertEqual(query['VERSION'],['2.0.1'])
            if urls is not None:urls.append(command[-3])
            bounds={s[0]:[float(v) for v in s[2:-1].split(',')] for s in query['SUBSET']}
            (west,east),(south,north)=bounds['x'],bounds['y'];east-=crop
            cols,rows=int((east-west)/25),int((north-south)/25)
            lines=[' '.join(f'{self.height(west+(j+.5)*25,south+(i+.5)*25):.6f}' for j in range(cols)) for i in reversed(range(rows))]
            if gap:lines[3]=' '.join(['-9999']*cols)
            Path(command[-1]).write_text('--wcs\nContent-Type: application/asc\n\n'
                f'ncols {cols}\nnrows {rows}\nxllcorner {west}\nyllcorner {south}\ncellsize 25.0\nNODATA_value -9999\n'+'\n'.join(lines)+'\n--wcs--\n')
        return run

    def acquire(self,out,scenarios,fetch,*args):
        loader=lambda split,*_:scenarios if split=='development' else []
        with patch('pandion.terrain_acquire.load_geographic_split',side_effect=loader), patch('pandion.terrain_acquire.subprocess.run',side_effect=fetch):
            return acquire_terrain(Path('unused'),out,*args)

    def test_acquisition_records_source_request_hashes_crs_and_timestamp(self):
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'dem';urls=[]
            sources=self.acquire(out,[self.scenario()],self.fetch(urls))
            manifest=json.loads((out/'sources.json').read_text())
            self.assertEqual(manifest['schema_version'],'nightjar-terrain-sources-0.1')
            self.assertEqual(manifest['units']['elevation'],'m')
            self.assertIsNone(manifest['seed'])
            self.assertTrue(manifest['created_at_utc'].endswith('Z'))
            source=sources['EMSR578']
            self.assertEqual((source['crs'],source['native_crs'],source['url']),('EPSG:25831','EPSG:25830',urls[0]))
            for key,name in (('raw_sha256','emsr578.asc'),('native_sha256','emsr578-native.asc')):
                self.assertEqual(source[key],sha256((out/name).read_bytes()).hexdigest())
            with self.assertRaises(ValueError):self.acquire(out,[self.scenario()],self.fetch())

    def test_heights_belong_to_cell_centres_in_every_utm_zone(self):
        """Regression for DATA-11: the origins are off the 25 m grid, as in the real incidents."""
        for activation,epsg,x0,y0 in (('EMSR837_AOI07',25830,245682.7,4447748.3),('EMSR578',25831,331136.44,4642171.57),
                                      ('EMSR602_AOI02',25829,690012.3,4700007.9)):
            scenario={'activation_id':activation,'crs':{'code':f'EPSG:{epsg}'},
                      'grid':{'rows':3,'cols':4,'cell_size_m':100,'origin_utm_easting_m':x0,'origin_utm_northing_m':y0}}
            with self.subTest(activation), tempfile.TemporaryDirectory() as temporary:
                out=Path(temporary)/'dem'
                sources=self.acquire(out,[scenario],self.fetch())
                grid=_assert_family_grids([scenario],activation)
                heights,_=_read_dem(out/terrain_filename(activation),grid,activation,sources[activation])
                for row in range(3):
                    for col in range(4):
                        x,y=x0+(col+.5)*100,y0+(row+.5)*100
                        if epsg!=25830:x,y=wgs84_to_utm(*utm_to_wgs84(x,y,zone=epsg-25800),zone=30)
                        self.assertAlmostEqual(heights[row][col],self.height(x,y),delta=.01)

    def test_missing_or_uncovered_heights_do_not_produce_a_source_manifest(self):
        for options in ({'gap':True},{'crop':150}):
            with self.subTest(options), tempfile.TemporaryDirectory() as temporary:
                out=Path(temporary)/'dem'
                with self.assertRaises(ValueError):self.acquire(out,[self.scenario()],self.fetch(**options))
                self.assertFalse((out/'sources.json').exists())

    def test_failed_second_acquisition_leaves_destination_untouched_and_can_retry(self):
        extra = {**self.scenario(), 'activation_id': 'EMSR602_AOI02', 'crs': {'code': 'EPSG:25829'}}
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                out = root / 'dem'
                if existing:
                    out.mkdir()

                def incomplete(command, check, **_kwargs):
                    if Path(command[-1]).name.startswith('emsr602'):
                        Path(command[-1]).write_text('truncated download')
                    else:
                        self.fetch()(command, check)

                with self.assertRaises(ValueError):
                    self.acquire(out, [self.scenario(), extra], incomplete)
                self.assertEqual(sorted(root.iterdir()), [out] if existing else [])
                self.assertEqual(list(out.glob('*')), [])
                sources = self.acquire(out, [self.scenario(), extra], self.fetch())
                self.assertEqual(set(sources), {'EMSR578', 'EMSR602_AOI02'})
                (root / 'plain').mkdir()
                self.assertEqual(out.stat().st_mode, (root / 'plain').stat().st_mode)
                self.assertEqual({path.name for path in root.iterdir()}, {'dem', 'plain'})

    def test_acquisition_checks_written_grid_with_family_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / 'dem'

            def shifted(path, grid, heights):
                path.write_text('ncols 2\nnrows 2\nxllcorner 331186.44\nyllcorner 4642171.57\n'
                                'cellsize 100\n1 2\n3 4\n')

            with patch('pandion.terrain_acquire._write_aligned', side_effect=shifted):
                with self.assertRaisesRegex(ValueError, 'x origin does not align'):
                    self.acquire(out, [self.scenario()], self.fetch())
            self.assertFalse(out.exists())

    @unittest.skipUnless(find_spec('rasterio'), 'needs the terrain extra')
    def test_copernicus_opens_self_contained_tiles(self):
        import numpy as np
        import rasterio
        from rasterio._env import get_gdal_config
        from rasterio.io import MemoryFile
        from rasterio.transform import Affine

        scenario = self.scenario()
        activation = scenario['activation_id']
        grid = _assert_family_grids([scenario], activation)
        rows, cols, size, x0, y0, crs = grid
        expected = np.array([[410, 420], [430, 440]], dtype='float32')
        option = 'GDAL_DISABLE_READDIR_ON_OPEN'
        before = get_gdal_config(option)
        with tempfile.TemporaryDirectory() as temporary, MemoryFile() as tile:
            with tile.open(driver='GTiff', width=cols, height=rows, count=1, crs=crs, dtype='float32',
                           transform=Affine(size, 0, x0, 0, -size, y0 + rows * size)) as dataset:
                dataset.write(expected, 1)

            def open_tile(_url):
                self.assertEqual(get_gdal_config(option), 'EMPTY_DIR')
                return tile.open()

            out = Path(temporary) / 'dem'
            outside_spain = {**ACTIVATIONS[activation], 'country': 'France'}
            with patch.dict(ACTIVATIONS, {activation: outside_spain}), patch.object(rasterio, 'open', side_effect=open_tile) as opened:
                sources = self.acquire(out, [scenario], None)
            self.assertTrue(opened.called)
            elevations, _ = _read_dem(out / terrain_filename(activation), grid, activation, sources[activation])
            np.testing.assert_array_equal(elevations, expected[::-1])
        self.assertEqual(get_gdal_config(option), before)

    def test_activation_filter_acquires_only_named_spanish_incidents(self):
        extra={'activation_id':'EMSR602_AOI02','crs':{'code':'EPSG:25829'},
               'grid':{'rows':2,'cols':2,'cell_size_m':100,'origin_utm_easting_m':700000.0,'origin_utm_northing_m':4700000.0}}
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)/'dem'
            sources=self.acquire(out,[self.scenario(),extra],self.fetch(),['EMSR602_AOI02'])
            self.assertEqual(set(sources),{'EMSR602_AOI02'})
            self.assertTrue((out/'emsr602-aoi02.asc').exists())
            with self.assertRaises(ValueError):self.acquire(Path(temporary)/'other',[self.scenario()],self.fetch(),['EMSR999'])

if __name__=='__main__':unittest.main()
