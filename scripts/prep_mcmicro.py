"""Split the MCMICRO exemplar-001 cycle files into one named OME-TIFF per field.

Sample:  cycle 8  -> DAPI, ECAD (membrane), FOXP3 (nuclear), NCAM
Control: cycle 2  -> DAPI + secondary-antibody-only channels, named like the cycle-8
         markers they share a filter with, so they act as negative controls.
"""
from pathlib import Path

import tifffile

SRC = Path(__file__).resolve().parents[1] / "data" / "public" / "mcmicro-001"
OUT = SRC / "fields"
NAMES = {"08": ["DAPI", "ECAD", "FOXP3", "NCAM"], "02": ["DAPI", "ECAD", "FOXP3", "NCAM"]}
ROLE = {"08": "sample", "02": "control"}

OUT.mkdir(exist_ok=True)
for cyc, names in NAMES.items():
    with tifffile.TiffFile(SRC / f"cycle-{cyc}.ome.tiff") as t:
        for i, s in enumerate(t.series):
            path = OUT / f"field{i}_{ROLE[cyc]}.ome.tif"
            tifffile.imwrite(path, s.asarray(), ome=True, photometric="minisblack",
                             metadata={"axes": "CYX", "Channel": {"Name": names},
                                       "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65,
                                       "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})
            print(path.name)
