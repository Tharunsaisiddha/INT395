"""Audits XML structure, column widths, terminology, Table V/III-B separation, and checksums on Submission DOCX."""

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import ImageFont

PAPER_DIR = Path(__file__).resolve().parent
DOCX_PATH = PAPER_DIR / "Localized_Heavy_Rainfall_Risk_Prediction_IEEE_Paper_Submission.docx"

with zipfile.ZipFile(DOCX_PATH) as zf:
    for name in zf.namelist():
        if name.endswith(".xml") or name.endswith(".rels"):
            ET.fromstring(zf.read(name))
    doc_root = ET.fromstring(zf.read("word/document.xml"))

WNS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ns = {"w": WNS}
f_reg = ImageFont.truetype(r"C:\Windows\Fonts\times.ttf", 80)
f_bld = ImageFont.truetype(r"C:\Windows\Fonts\timesbd.ttf", 80)
f_itl = ImageFont.truetype(r"C:\Windows\Fonts\timesi.ttf", 80)

wraps = 0
for ti, tbl in enumerate(doc_root.findall(".//w:tbl", ns)):
    cols = [int(g.attrib[f"{{{WNS}}}w"]) for g in tbl.findall("./w:tblGrid/w:gridCol", ns)]
    tblw = int(tbl.find("./w:tblPr/w:tblW", ns).attrib[f"{{{WNS}}}w"])
    mar_l = tbl.find("./w:tblPr/w:tblCellMar/w:left", ns)
    pad = int(mar_l.attrib[f"{{{WNS}}}w"]) * 2 if mar_l is not None else 0
    assert sum(cols) == tblw, f"Tbl #{ti} width mismatch: {sum(cols)} != {tblw}"
    for ri, tr in enumerate(tbl.findall("./w:tr", ns)):
        tcs = tr.findall("./w:tc", ns)
        assert len(tcs) == len(cols)
        for ci, tc in enumerate(tcs):
            for pi, p_el in enumerate(tc.findall("./w:p", ns)):
                txt = "".join(t.text or "" for t in p_el.findall(".//w:t", ns))
                is_b = p_el.find(".//w:b", ns) is not None
                is_i = p_el.find(".//w:i", ns) is not None
                f = f_bld if is_b else (f_itl if is_i else f_reg)
                sz_el = p_el.find(".//w:sz", ns)
                pt = int(sz_el.attrib[f"{{{WNS}}}val"]) / 2.0 if sz_el is not None else 8.0
                if txt:
                    need = (f.getlength(txt) * 2.0) * (pt / 8.0) + pad
                    if need > cols[ci] * 0.98:
                        print(f"WRAP Tbl#{ti} r{ri} c{ci}: {txt!r} ({int(need)} > {cols[ci]})")
                        wraps += 1

all_ps = ["".join(t.text or "" for t in p.findall(".//w:t", ns)) for p in doc_root.findall(".//w:p", ns)]
full_txt = "\n".join(all_ps)
abs_p = [p for p in all_ps if p.startswith("Abstract")][0]
abs_words = len(abs_p.split()) - 1
cites = sorted(set(int(m) for m in re.findall(r"\[(\d+)\]", full_txt)))

tbls = doc_root.findall(".//w:tbl", ns)
def rows_of(idx):
    return [["".join(t.text or "" for t in tc.findall(".//w:t", ns)) for tc in tr.findall("./w:tc", ns)] for tr in tbls[idx].findall("./w:tr", ns)[1:]]

t1 = next(rows_of(i) for i in range(len(tbls)) if any(r and r[0] == "C0" for r in rows_of(i)))
t5 = next(rows_of(i) for i in range(len(tbls)) if any(r and r[0].startswith("C4: Heavy") for r in rows_of(i)))
t7 = next(rows_of(i) for i in range(len(tbls)) if any(r and r[0].startswith("Northern & Himalayan") for r in rows_of(i)))
assert sum(int(r[3].replace(",", "")) for r in t1) == 15000
assert sum(int(r[3].replace(",", "")) for r in t1 if r[0] in ("C4", "C5", "C6")) == 3269
assert sum(int(r[1].replace(",", "")) for r in t5[4:7]) == 3269
assert sum(int(r[1].replace(",", "")) for r in t7[:5]) == 15000
assert sum(int(r[2].replace(",", "")) for r in t7[:5]) == 3269
assert sum(int(r[1].replace(",", "")) for r in t7[5:]) == 15000
assert sum(int(r[2].replace(",", "")) for r in t7[5:]) == 3269
# Ensure OVR ROC-AUC & OVR PR-AUC columns of Table V NEVER contain accuracy strings!
for r in t5:
    assert "Acc" not in r[5] and "Acc" not in r[6], f"Accuracy misplaced into Table V AUC column: {r}"
assert cites == list(range(1, 13))
assert wraps == 0, f"Detected {wraps} cell wrap warnings!"
assert "13 precipitation lags" not in full_txt.lower(), "Forbidden phrase '13 precipitation lags' found!"
assert "confirming unbiased centering" not in full_txt.lower(), "Forbidden phrase 'confirming unbiased centering' found!"
assert "retrospective NWP-conditioned classification" not in full_txt, "Must not imply archived NWP runs exist locally!"
assert "18.13M documented historical cells" not in full_txt, "Removed unverified 18.13M cell count claim!"
assert "N/A" in "\n".join(" ".join(r) for r in t7), "Expected N/A for undefined zero-positive / zero-alert metrics in Table VII!"
print(f"SUBMISSION DOCX AUDIT PASSED: wraps={wraps}, abstract_words={abs_words}, cites={cites}, checksums=15000/3269 exact, Table V & Provenance verified!")
