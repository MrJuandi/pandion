"""The documents and the code say the same: links, modules, options, decisions and fields."""
import ast
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tomllib
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

# Modules that no longer exist, named on purpose.
KNOWN_MODULES = {
    ("docs/DECISIONS.md", "pandion.viewer3d"),  # D-48 records the viewers it merged and removed
    ("docs/DECISIONS.md", "pandion.viewer_models"),
}
# Options of other programs in the text of USAGE.md: http.server and site/render_media.cjs.
KNOWN_OPTIONS = {"--bind", "--still"}

FORMAT_MODULES = ("geographic_integrated", "geographic_family", "environment", "observation", "fleet_variants",
                  "stress_variants", "multi_ignition_family")
# Keys of the simulator's own working dictionaries; they never leave it.
INTERNAL_KEYS = {"pos", "water", "free_at", "task", "t0", "from", "to", "arrive", "dist"}


def _files() -> list[str]:
    """Files of the repository, including new ones not yet added."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return sorted({name for name in out.split("\0") if name and (ROOT / name).is_file()})


def _without_code(text: str) -> str:
    text = re.sub(r"^(```|~~~).*?^\1[^\n]*$", "", text, flags=re.M | re.S)
    return re.sub(r"(`+)(?!`).+?(?<!`)\1(?!`)", "", text)


def _anchors(text: str) -> set[str]:
    """Anchors GitHub gives to the headings, plus explicit ones."""
    text = re.sub(r"^(```|~~~).*?^\1[^\n]*$", "", text, flags=re.M | re.S)
    found, seen = set(re.findall(r'<a (?:id|name)="([^"]+)"', text)), {}
    for heading in re.findall(r"^#{1,6} +(.+?) *#*$", text, flags=re.M):
        heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        found.add(f"{slug}-{count}" if count else slug)
    return found


def _broken_links(name: str, texts: dict[str, str], files: set[str]) -> list[str]:
    folders = {str(parent) for file in files for parent in PurePosixPath(file).parents}
    text = _without_code(texts[name])
    links = re.findall(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)", text) + re.findall(r"^\[[^\]]+\]:\s*(\S+)", text, flags=re.M)
    broken = []
    for link in links:
        if re.match(r"[a-z][a-z0-9+.-]*:", link, flags=re.I):
            continue
        path, _, anchor = unquote(link).partition("#")
        target = name
        if path:
            parts = []
            for part in (PurePosixPath(name).parent / path).parts:
                if part == ".." and parts:
                    parts.pop()
                else:
                    parts.append(part)
            target = str(PurePosixPath(*parts)) if parts else "."
        if target not in files and target not in folders:
            broken.append(f"{name}: {link}: no such file")
        elif anchor and target in texts and anchor not in _anchors(texts[target]):
            broken.append(f"{name}: {link}: no such heading")
    return broken


def _commands(text: str) -> list[tuple[str, list[str]]]:
    """(module, arguments) of every ``python -m pandion.x`` in code blocks and in inline code."""
    blocks = re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.M | re.S)
    inline = re.findall(r"`([^`\n]+)`", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S))
    lines = [line for block in blocks for line in block.replace("\\\n", " ").splitlines()] + inline
    found = []
    for line in lines:
        for match in re.finditer(r"-m pandion(?:\.(\w+))?(?=\s|$)([^|;&]*)", line):
            arguments = match[2]
            try:
                arguments = shlex.split(arguments, comments=True)
            except ValueError:  # an apostrophe in a comment
                arguments = arguments.split()
            found.append((match[1] or "__main__", arguments))
    return found


def _options(module: str) -> dict[str, set[str]]:
    """Options of a module's parser, read from its source; ``""`` holds those valid with every subcommand."""
    options: dict[str, set[str]] = {"": {"--help", "-h"}}
    tree = ast.parse((ROOT / "pandion" / f"{module}.py").read_text(encoding="utf-8"))
    owners = {}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    looped: dict[str, set[str]] = {}  # for option in ("a", "b"): parser.add_argument(f"--{option}")
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, ast.Tuple):
            looped.setdefault(node.target.id, set()).update(
                str(item.value) for item in node.iter.elts if isinstance(item, ast.Constant))
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "add_parser"):
            owners[node.targets[0].id] = node.value.args[0].value
            options[node.value.args[0].value] = set()
    for node in calls:
        if node.func.attr != "add_argument":
            continue
        # A parser held in a loop variable is not resolved: its options count for every subcommand.
        owner = owners.get(getattr(node.func.value, "id", None), "")
        for argument in node.args:
            if isinstance(argument, ast.Constant) and str(argument.value).startswith("-"):
                options[owner].add(argument.value)
            elif isinstance(argument, ast.JoinedStr):
                names = [""]
                for part in argument.values:  # a loop over an imported constant is left as a wildcard
                    values = {part.value} if isinstance(part, ast.Constant) else looped.get(getattr(part.value, "id", None), {"*"})
                    names = [name + value for name in names for value in values]
                if "--*" in names:
                    raise ValueError(f"cannot read the options of pandion.{module}")
                options[owner].update(names)
    return options


def _unknown_options(text: str) -> list[str]:
    unknown = []
    for module, arguments in _commands(text):
        if not (ROOT / "pandion" / f"{module}.py").is_file():
            unknown.append(f"pandion.{module}: no such module")
            continue
        options = _options(module)
        known = options[""].union(*(options[name] for name in options if name and name in arguments[:1]))
        for argument in arguments:
            option = argument.strip("[]().,").split("=")[0]
            if option.startswith("--") and not any(
                    re.fullmatch(re.escape(name).replace(r"\*", r"\w+"), option) for name in known):
                unknown.append(f"pandion.{module} {option}")
    return unknown


def _unknown_options_in_prose(text: str) -> set[str]:
    """Options in inline code that no module has. A paragraph can mix modules, so it is not checked against one."""
    known = {name for path in (ROOT / "pandion").glob("*.py") for names in _options(path.stem).values() for name in names}
    prose = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    options = set(re.findall(r"(?<![\w-])--[a-z][\w-]*", " ".join(re.findall(r"`([^`\n]+)`", prose))))
    return {option for option in options
            if not any(re.fullmatch(re.escape(name).replace(r"\*", r"\w+"), option) for name in known)}


def _tree(module: str) -> ast.Module:
    return ast.parse((ROOT / "pandion" / f"{module}.py").read_text(encoding="utf-8"))


def _function(module: str, name: str) -> ast.FunctionDef:
    return next(node for node in ast.walk(_tree(module)) if isinstance(node, ast.FunctionDef) and node.name == name)


def _written_keys(function: ast.AST) -> set[str]:
    """Keys of the dictionaries a function builds, or adds to with ``x["key"] = ...``."""
    keys = {key.value for node in ast.walk(function) if isinstance(node, ast.Dict) for key in node.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)}
    return keys | {node.slice.value for node in ast.walk(function)
                   if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                   and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)}


def _listed_fields(text: str) -> list[str]:
    """First cell of every row in the tables whose first heading is Field."""
    fields, inside = [], False
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if not cells:
            inside = False
        elif cells[0] == "Field":
            inside = True
        elif inside and not set(cells[0]) <= set("-:"):
            fields.append(cells[0].strip("`"))
    return fields


class DocumentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.files = set(_files())
        except (OSError, subprocess.CalledProcessError):
            raise unittest.SkipTest("needs a Git checkout")
        cls.texts = {name: (ROOT / name).read_text(encoding="utf-8") for name in sorted(cls.files) if name.endswith(".md")}
        cls.format = cls.texts["docs/SCENARIO_FORMAT.md"]

    def test_internal_links_and_anchors_resolve(self):
        self.assertEqual([], [problem for name in self.texts for problem in _broken_links(name, self.texts, self.files)])

    def test_named_modules_exist(self):
        missing = {(name, module) for name, text in self.texts.items() for module in re.findall(r"(?<![\w/.-])pandion\.[a-z]\w*", text)
                   if f"{module.replace('.', '/')}.py" not in self.files}
        self.assertEqual(KNOWN_MODULES, missing)

    def test_documented_options_exist(self):
        usage = self.texts["docs/USAGE.md"]
        self.assertGreater(len(_commands(usage)), 30)
        self.assertEqual([], [(name, option) for name, text in self.texts.items() for option in _unknown_options(text)])
        self.assertEqual(KNOWN_OPTIONS, _unknown_options_in_prose(usage))

    def test_quick_start_names_a_supported_python(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        major_minor = re.match(r">=(\d+\.\d+)", project["requires-python"]).group(1)
        readme_quick_start = self.texts["README.md"].split("## Try it", 1)[1].split("###", 1)[0]
        guide_quick_start = self.texts["docs/GETTING_STARTED.md"].split("## 1. First replay", 1)[1].split("## 2.", 1)[0]
        self.assertIn(f"Python {major_minor}", readme_quick_start)
        for section in (readme_quick_start, guide_quick_start):
            for module in ("pandion.integrated", "pandion.viewer"):
                self.assertIn(f"python{major_minor} -m {module} ", section)

    def test_cited_decisions_exist(self):
        recorded = set(re.findall(r"^\| (D-\d+) \|", self.texts["docs/DECISIONS.md"], flags=re.M))
        self.assertGreater(len(recorded), 100)
        cited = {(name, number) for name, text in self.texts.items() for number in re.findall(r"\bD-\d+\b", text)}
        self.assertEqual([], sorted((name, number) for name, number in cited if number not in recorded))

    def test_listed_fields_exist_in_the_code(self):
        known = {node.value for module in FORMAT_MODULES for node in ast.walk(_tree(module))
                 if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        fields = _listed_fields(self.format)
        self.assertGreater(len(fields), 150)
        self.assertEqual([], [field for field in fields if not {part.removesuffix("[]") for part in field.split(".")} <= known])

    def test_written_fields_are_listed(self):
        """A field added to the simulator or to the scenario builder must reach the reference."""
        written = (_written_keys(_function("geographic_integrated", "geographic_episode"))
                   | _written_keys(_function("geographic_family", "generate_geographic_scenario")))
        named = set(re.findall(r"\w+", " ".join(re.findall(r"`([^`\n]+)`", self.format))))
        self.assertEqual(set(), written - named - INTERNAL_KEYS)

    def test_index_lists_every_document(self):
        documents = {name.removeprefix("docs/") for name in self.texts if name.startswith("docs/")} - {"README.md"}
        self.assertEqual(set(), documents - set(re.findall(r"\]\(([^)#]+)\)", self.texts["docs/README.md"])))


if __name__ == "__main__":
    unittest.main()
