"""C declarations of the runtime tables: sizes must equal the layouts the parsers decode."""

import pytest

import binaryninja as bn
from go_recover.core.moduledata import LAYOUTS, parse_moduledata
from go_recover.core.pclntab import PclnVersion
from go_recover.core.rtypes import runtime_c_definitions
from go_recover.core.types import Kind, TypeLayout, header_size, uncommon_offset
from gofixtures import GO_MODULEDATA, moduledata_fixture


def _parsed(defs, ptrsize):
    view = bn.BinaryView(b"", arch=bn.Architecture("test", ptrsize))
    return {str(k): v for k, v in view.parse_types_from_string(defs.source).types.items()}


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("ptrsize", [8, 4])
def test_moduledata_struct_matches_every_layout(layout, ptrsize):
    defs = runtime_c_definitions(ptrsize, moduledata_layout=layout)
    parsed = _parsed(defs, ptrsize)
    blob = moduledata_fixture(layout, {}, ptrsize=ptrsize)
    assert parsed["go_moduledata"].width == defs.sizes["go_moduledata"] == len(blob)
    md = parse_moduledata(blob, 0, arch="amd64" if ptrsize == 8 else "386", layout=layout)
    assert md.size == defs.sizes["go_moduledata"]
    members = {name for _off, name, _text in parsed["go_moduledata"].members}
    assert {name for name, _kind in GO_MODULEDATA[layout]} - {"pcHeader"} <= members | {"pcheader"}
    assert defs.moduledata == "go_moduledata" and defs.pcheader is None and defs.kind_structs == {}


@pytest.mark.parametrize("version, size64, size32", [(PclnVersion.V12, 16, 12), (PclnVersion.V116, 64, 36),
                                                    (PclnVersion.V118, 72, 40), (PclnVersion.V120, 72, 40)])
def test_pcheader_and_functab(version, size64, size32):
    for ptrsize, size in ((8, size64), (4, size32)):
        defs = runtime_c_definitions(ptrsize, pclntab_version=version)
        parsed = _parsed(defs, ptrsize)
        assert parsed["go_pcheader"].width == defs.sizes["go_pcheader"] == size
        functab = 8 if version.offset_functab else 2 * ptrsize
        assert parsed["go_functab"].width == functab and defs.functab == "go_functab"


@pytest.mark.parametrize("layout", [TypeLayout(), TypeLayout(swiss_maps=False), TypeLayout(swiss_maps=False,
                                                                                         map_hasher=False),
                                    TypeLayout.for_go_version((1, 7)), TypeLayout.for_go_version((1, 27))])
@pytest.mark.parametrize("ptrsize", [8, 4])
def test_descriptor_structs(layout, ptrsize):
    defs = runtime_c_definitions(ptrsize, type_layout=layout)
    parsed = _parsed(defs, ptrsize)
    assert parsed["go_type"].width == header_size(ptrsize)
    for kind in (Kind.Array, Kind.Chan, Kind.Func, Kind.Interface, Kind.Pointer, Kind.Slice, Kind.Struct, Kind.Map):
        name = defs.descriptor(kind)
        swiss, hasher = layout.map_layouts()[0]
        assert parsed[name].width == uncommon_offset(kind, ptrsize, swiss, hasher,
                                                      map_strides=layout.map_strides), kind
    assert defs.descriptor(Kind.Int) == "go_type"
    assert parsed["go_uncommontype"].width == layout.uncommon_size
    assert parsed["go_method"].width == 16 and parsed["go_imethod"].width == 8
    assert parsed["go_structfield"].width == 3 * ptrsize
    assert parsed["go_string"].width == 2 * ptrsize and parsed["go_slice"].width == 3 * ptrsize


def test_ambiguous_map_layout_has_no_map_struct():
    defs = runtime_c_definitions(8, type_layout=TypeLayout(swiss_maps=None))
    assert "go_maptype" not in defs.sizes and defs.descriptor(Kind.Map) == "go_type"
    assert Kind.Map not in defs.kind_structs and defs.names[0] == "go_string"


def test_everything_together_and_errors():
    defs = runtime_c_definitions(8, moduledata_layout="go1.26", pclntab_version=PclnVersion.V120,
                                 type_layout=TypeLayout())
    parsed = _parsed(defs, 8)
    assert set(defs.sizes) <= set(parsed)
    assert all(parsed[name].width == size for name, size in defs.sizes.items())
    with pytest.raises(ValueError):
        runtime_c_definitions(2)
    with pytest.raises(ValueError):
        runtime_c_definitions(8, moduledata_layout="go9.99")
