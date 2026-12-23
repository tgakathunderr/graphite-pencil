"""Everything is in pyproject.toml, but for one thing it cannot say: a wheel that carries
the built Rust brain belongs to one kind of machine. Without it the wheel is plain Python,
and the numpy brain is used."""
from pathlib import Path

from setuptools import Distribution, setup

RUST = Path(__file__).parent / "graphite_pencil" / "bib3_rs"


class Built(Distribution):
    def has_ext_modules(self) -> bool:
        return any(RUST.glob("bib3_rs.pyd")) or any(RUST.glob("bib3_rs.so"))


# The Rust brain is built against the stable interface, so one wheel suits every Python.
setup(distclass=Built, options={"bdist_wheel": {"py_limited_api": "cp310"}})
