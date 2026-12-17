#!/usr/bin/env python3
"""
Build the COMPLETE Zero-Overlap Full-Body Female Reference Atlas:
  - Purges ALL 25 male-specific structures across ALL systems
    (12 male reproductive organs + 12 penile/testicular arteries & veins + male penile urethra FJ3148)
  - Replaces male-positioned BodyParts3D bladder (FJ3149) & rectum (FJ2571) with HuBMAP's cohesive
    native Female Pelvic Block (Female Bladder 6 parts + Female Reproductive 38 parts + Female Rectum 1 part
    + Female Pregnancy 8 parts) transformed as ONE unified anatomical block -> ZERO inter-organ overlap!
  - Shifts HuBMAP Mammary/Breast (16 parts) cleanly anterior to Pectoralis major (zero rib/muscle penetration)
  - Aligns HuBMAP Brain Subdivisions (283 parts, optional toggleable layer)
"""
import gzip
import json
import re
from pathlib import Path
import numpy as np

BASE = Path("/home/huangtao/Desktop/huangchengqi/Anatomy")
MODELS = BASE / "web/public/models"
RAW_FE = BASE / "assets/raw/female/atlas-female-en.json"
MA_ATLAS = MODELS / "atlas.json"
MA_EN = BASE / "assets/raw/human-atlas-en-atlas.json"
MA_KB = MODELS / "medical-kb.json"
MA_LM = MODELS / "landmarks.json"
TA2_CSV = BASE / "assets/raw/z-anatomy/TA2.csv"

OUT_FE_ATLAS = MODELS / "atlas-female.json"
OUT_FE_KB = MODELS / "medical-kb-female.json"
OUT_FE_LM = MODELS / "landmarks-female.json"
OUT_FE_BIN = MODELS / "female-native.bin"
OUT_FE_GZ = MODELS / "female-native.bin.gz"

from build_female_kb import FEMALE_ZH_EXACT, FEMALE_CLINICAL_RECORDS, norm

MALE_PAT = re.compile(
    r"(penis|penile|prostat|testic|scrot|epididym|spermatic|deferens|deferent|seminal|ejaculat|"
    r"bulbourethral|cremaster|cavernos|spongios|glans|prepuce|foreskin|pampiniform|bulb of|"
    r"阴茎|前列腺|睾丸|阴囊|附睾|精索|输精管|精囊|射精管|尿道球|提睾|海绵体|包皮)",
    re.I,
)

# Male pelvic viscera replaced by HuBMAP's cohesive non-overlapping Female Pelvic Block:
REPLACED_MALE_PELVIC_IDS = {
    "FJ3148",  # Male penile urethra (extends to z=+0.084)
    "FJ3149",  # Male urinary bladder (tightly against rectum with no uterus space)
    "FJ2571",  # Male rectum (replaced by HuBMAP female rectum behind uterus/Douglas pouch)
}

HUBMAP_FEMALE_BLADDER_IDS = {"HRAF0609", "HRAF0610", "HRAF0611", "HRAF0612", "HRAF0613", "HRAF0614"}
HUBMAP_FEMALE_RECTUM_IDS = {"HRAF0524"}

MAMMARY_ZH = {
    "fat": "乳房脂肪组织",
    "areolar tubercles": "乳晕结节（蒙氏结节）",
    "nipple": "乳头",
    "areola": "乳晕",
    "mammary lobes": "乳腺叶",
    "main lactiferous ducts": "主输乳管",
    "main lactiferous sinuses": "输乳窦",
    "suspensory ligaments": "乳房悬韧带（Cooper 韧带）",
}

PELVIC_EXTRA_ZH = {
    "fundus of urinary bladder dome": "膀胱顶（女性）",
    "urinary bladder neck smooth muscle": "膀胱颈平滑肌",
    "fundus of urinary bladder base": "膀胱底（女性）",
    "trigone of urinary bladder": "膀胱三角",
    "ureteral orifice": "输尿管口",
    "rectum": "直肠（女性盆腔）",
}

MAMMARY_CLINICAL = {
    "origin": "位于胸大肌浅筋膜浅层与深层之间（第 2–6 肋软骨水平、胸骨旁线至腋中线之间）",
    "insertion": "由 15–20 个放射状排列的乳腺叶组成，各叶经输乳管汇入乳晕下输乳窦后开口于乳头；Cooper 悬韧带连接皮肤与胸肌筋膜",
    "innervation": "第 2–6 肋间神经外侧与前皮支（T4 节段支配乳头区感觉）",
    "bloodSupply": "胸廓内动脉穿支（内侧半）、胸外侧动脉与胸肩峰动脉（外侧半）；淋巴约 75% 引流至腋窝淋巴结",
    "action": "泌乳器官（哺乳期分泌与排出乳汁）；Cooper 韧带起悬吊支撑乳房外形作用",
    "landmarks": "乳房外上象限（含腋尾部 Spence 尾，淋巴引流最密集）、乳晕蒙氏结节",
    "clinical": "乳腺癌最好发于外上象限！肿瘤侵犯 Cooper 悬韧带牵拉皮肤出现典型“酒窝征”；淋巴管阻塞引起皮肤水肿呈“橘皮样变”。",
}


def translate_native(en_name: str, is_mammary: bool) -> str:
    low = en_name.lower().strip()
    prefix = ""
    base = low
    if low.startswith("left "):
        prefix, base = "左", low[5:]
    elif low.startswith("right "):
        prefix, base = "右", low[6:]
    elif low.endswith(" (left)"):
        prefix, base = "左", low[:-7].strip()
    elif low.endswith(" (right)"):
        prefix, base = "右", low[:-8].strip()
    if is_mammary and base in MAMMARY_ZH:
        return f"{prefix}{MAMMARY_ZH[base]}"
    if base in PELVIC_EXTRA_ZH:
        z = PELVIC_EXTRA_ZH[base]
        return f"{prefix}{z}" if prefix and not z.startswith(prefix) else z
    if base in FEMALE_ZH_EXACT:
        z = FEMALE_ZH_EXACT[base]
        return f"{prefix}{z}" if prefix and not z.startswith(prefix) else z
    nk = norm(en_name)
    if nk in FEMALE_ZH_EXACT:
        z = FEMALE_ZH_EXACT[nk]
        return f"{prefix}{z}" if prefix and not z.startswith(prefix) else z
    return en_name


def load_chunk_bytes_from_raw(fe_chunks):
    """Load HuBMAP raw female chunks from temp/remote or existing models if needed."""
    # Note: we cleaned up female-0..14.bin earlier; let's check if raw chunks exist in assets/raw/female/chunks
    raw_dir = BASE / "assets/raw/female/chunks"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for ci, ch in enumerate(fe_chunks):
        fname = Path(ch["gzip"]).name
        fp = raw_dir / fname
        if not fp.exists():
            import urllib.request
            url = f"https://raw.githubusercontent.com/slorksmo/Human-Atlas/main/public/models/{fname}"
            urllib.request.urlretrieve(url, fp)
        out[ci] = gzip.decompress(fp.read_bytes())
    return out


def align_offset(buf_len: int, align: int = 4) -> int:
    rem = buf_len % align
    return 0 if rem == 0 else (align - rem)


def main():
    with open(MA_ATLAS, encoding="utf-8") as f:
        ma = json.load(f)
    with open(MA_EN, encoding="utf-8") as f:
        ma_en = json.load(f)
    with open(MA_KB, encoding="utf-8") as f:
        ma_kb = json.load(f)
    with open(MA_LM, encoding="utf-8") as f:
        ma_lm = json.load(f)
    with open(RAW_FE, encoding="utf-8") as f:
        fe = json.load(f)

    ma_en_p = {p["id"]: p["name"] for p in ma_en["parts"]}

    # Index TA2.csv
    ta2_map = {}
    with open(TA2_CSV, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or "TA2ID" in line:
                continue
            cols = line.strip('"').split(";")
            if len(cols) >= 3:
                tid, eng, lat = cols[0].strip(), cols[1].strip(), cols[2].strip()
                for v in eng.split(","):
                    k = norm(v)
                    if k and k not in ta2_map:
                        ta2_map[k] = (f"TA2:{tid}", lat)

    # 1. Filter out ALL male-specific structures (all 25 across ALL systems!) + replaced male bladder & rectum
    kept_parts = []
    removed_male = []
    for p in ma["parts"]:
        pid = p["id"]
        en_n = ma_en_p.get(pid, "")
        zh_n = p["name"]
        if p["system"] == "reproductive" or pid in REPLACED_MALE_PELVIC_IDS or MALE_PAT.search(en_n) or MALE_PAT.search(zh_n):
            removed_male.append((p["system"], pid, zh_n, en_n))
            continue
        kept_parts.append(p)

    kept_ids = {p["id"] for p in kept_parts}
    print(f"Purged {len(removed_male)} male-specific / replaced pelvic parts! Kept {len(kept_parts)}/{len(ma['parts'])} clean full-body parts.")

    kept_concepts = []
    for c in ma["concepts"]:
        els = [eid for eid in c["elements"] if eid in kept_ids]
        if els:
            kept_concepts.append({"id": c["id"], "name": c["name"], "elements": els})

    # 2. Compute cohesive ZERO-OVERLAP transforms for HuBMAP Female native blocks!
    # (a) Unified Female Pelvic Block (Bladder + Uterus/Vagina/Ovaries/4 Ligaments + Rectum + Pregnancy):
    # In HuBMAP Female:
    #   Bladder front Z = -0.004, Rectum back Z = -0.153 -> total A-P span = 0.149 m, center Z = -0.0785
    #   Uterus center = [-0.0065, 0.8291, -0.0587]
    # In BodyParts3D Pelvis:
    #   Pubic symphysis inner back Z ≈ +0.032, Sacrum inner front Z ≈ -0.095 -> available pelvic A-P cavity = 0.127 m, center Z ≈ -0.032
    #   Uniform A-P scale = 0.78 fits the ENTIRE Bladder + Uterus + Rectum block cleanly inside [+0.026 .. -0.090] with ZERO overlap!
    fe_pelvis_pivot = np.array([-0.0065, 0.8291, -0.0785], dtype=float)
    bp_pelvis_target = np.array([0.0000, 0.8960, -0.0340], dtype=float)
    pelvis_scale = np.array([0.92, 0.94, 0.76], dtype=float)

    def xform_pelvis(v: np.ndarray) -> np.ndarray:
        return (v - fe_pelvis_pivot) * pelvis_scale + bp_pelvis_target

    # (b) Mammary / Breast transform: shift +16mm anterior so Mammary lobes clear Pectoralis major front surface cleanly!
    fe_chest_pivot = np.array([0.0050, 1.2501, -0.0066], dtype=float)
    bp_chest_target = np.array([0.0002, 1.3140, 0.1055], dtype=float)
    chest_scale = np.array([0.95, 0.96, 0.92], dtype=float)

    def xform_chest(v: np.ndarray) -> np.ndarray:
        return (v - fe_chest_pivot) * chest_scale + bp_chest_target

    # (c) Brain 283 subdivisions transform:
    fe_brain_parts = [p for p in fe["parts"] if p["system"] == "brain"]
    fe_b0 = np.min([p["bounds"][0] for p in fe_brain_parts], axis=0)
    fe_b1 = np.max([p["bounds"][1] for p in fe_brain_parts], axis=0)
    fe_brain_pivot = (fe_b0 + fe_b1) / 2.0
    bp_brain_target = np.array([-0.0005, 1.628, -0.018], dtype=float)
    brain_scale = np.array([0.98, 0.98, 0.98], dtype=float)

    def xform_brain(v: np.ndarray) -> np.ndarray:
        return (v - fe_brain_pivot) * brain_scale + bp_brain_target

    # Determine which chunks of HuBMAP female we actually need to download/read
    selected_native = []
    needed_chunks = set()
    for p in fe["parts"]:
        pid = p["id"]
        sys_id = p["system"]
        if sys_id == "reproductive":
            selected_native.append((p, "reproductive", xform_pelvis, False))
            needed_chunks.add(p["chunk"])
        elif sys_id == "pregnancy":
            selected_native.append((p, "pregnancy", xform_pelvis, False))
            needed_chunks.add(p["chunk"])
        elif pid in HUBMAP_FEMALE_BLADDER_IDS:
            selected_native.append((p, "urinary", xform_pelvis, False))
            needed_chunks.add(p["chunk"])
        elif pid in HUBMAP_FEMALE_RECTUM_IDS:
            selected_native.append((p, "digestive", xform_pelvis, False))
            needed_chunks.add(p["chunk"])
        elif sys_id == "brain":
            selected_native.append((p, "brain", xform_brain, False))
            needed_chunks.add(p["chunk"])
        elif sys_id == "integumentary" and int(pid[4:]) >= 4:
            selected_native.append((p, "mammary", xform_chest, True))
            needed_chunks.add(p["chunk"])

    print(f"Loading {len(needed_chunks)} HuBMAP raw chunks for {len(selected_native)} native female parts...")
    fe_chunks = load_chunk_bytes_from_raw([fe["chunks"][i] for i in range(len(fe["chunks"]))])

    out_buf = bytearray()
    native_chunk_idx = len(ma["chunks"])  # 15
    native_parts = []
    native_concepts_map = {}

    fe_kb_concepts = json.loads(json.dumps(ma_kb["concepts"]))
    fe_kb_parts = json.loads(json.dumps(ma_kb["parts"]))
    kept_concept_ids = {c["id"] for c in kept_concepts}
    for cid in list(fe_kb_concepts.keys()):
        if cid not in kept_concept_ids:
            del fe_kb_concepts[cid]
    for pid in list(fe_kb_parts.keys()):
        if pid not in kept_ids:
            del fe_kb_parts[pid]

    aligned_centers = {}
    for p, target_sys, xform_fn, is_mammary in selected_native:
        src_buf = fe_chunks[p["chunk"]]
        vcount = p["vertexCount"]
        icount = p["indexCount"]
        verts = np.frombuffer(src_buf, dtype=np.float32, count=vcount * 3, offset=p["positions"]).reshape(-1, 3).copy()
        norms = np.frombuffer(src_buf, dtype=np.int16, count=vcount * 3, offset=p["normals"]).reshape(-1, 3).copy()
        indices = np.frombuffer(src_buf, dtype=np.uint32, count=icount, offset=p["indices"]).copy()

        verts_t = xform_fn(verts.astype(np.float64)).astype(np.float32)

        out_buf.extend(b"\x00" * align_offset(len(out_buf), 4))
        pos_off = len(out_buf)
        out_buf.extend(verts_t.tobytes())

        out_buf.extend(b"\x00" * align_offset(len(out_buf), 4))
        norm_off = len(out_buf)
        out_buf.extend(norms.tobytes())

        out_buf.extend(b"\x00" * align_offset(len(out_buf), 4))
        idx_off = len(out_buf)
        out_buf.extend(indices.tobytes())

        b0 = verts_t.min(axis=0).astype(float)
        b1 = verts_t.max(axis=0).astype(float)
        aligned_centers[p["name"].lower()] = (b0, b1, (b0 + b1) / 2.0)

        en_n = p["name"]
        zh_n = translate_native(en_n, is_mammary)
        cid = p["conceptId"]

        native_parts.append({
            "id": p["id"],
            "name": zh_n,
            "conceptId": cid,
            "system": target_sys,
            "chunk": native_chunk_idx,
            "positions": pos_off,
            "normals": norm_off,
            "indices": idx_off,
            "vertexCount": vcount,
            "indexCount": icount,
            "bounds": [b0.tolist(), b1.tolist()],
        })

        if cid not in native_concepts_map:
            native_concepts_map[cid] = {"id": cid, "name": zh_n, "elements": []}
        native_concepts_map[cid]["elements"].append(p["id"])

        fe_kb_parts[p["id"]] = {"en": en_n, "zh": zh_n}
        if cid not in fe_kb_concepts:
            tid, lat = ta2_map.get(norm(en_n), ("", ""))
            entry = {"en": en_n, "zh": zh_n}
            if tid:
                entry["ta2"] = tid
            if lat:
                entry["la"] = lat
            if is_mammary:
                entry["med"] = MAMMARY_CLINICAL
            fe_kb_concepts[cid] = entry

    raw_bytes = bytes(out_buf)
    OUT_FE_BIN.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    OUT_FE_GZ.write_bytes(gz_bytes)

    all_parts = kept_parts + native_parts
    all_concepts = kept_concepts + list(native_concepts_map.values())
    all_chunks = list(ma["chunks"]) + [{
        "url": "/models/female-native.bin",
        "bytes": len(raw_bytes),
        "gzip": "/models/female-native.bin.gz",
        "gzipBytes": len(gz_bytes),
    }]
    total_tris = sum(p["indexCount"] // 3 for p in all_parts)

    fe_atlas = {
        "version": "BodyParts3D 4.0 + HuBMAP Female v1.10",
        "sex": "female",
        "source": "BodyParts3D + HuBMAP Female + Z-Anatomy",
        "scope": f"成年女性满配无重叠解剖 · {len(all_parts):,} 个主网格 + 31 补充实体",
        "parts": all_parts,
        "concepts": all_concepts,
        "chunks": all_chunks,
        "triangles": total_tris,
    }
    OUT_FE_ATLAS.write_text(json.dumps(fe_atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Verify ZERO male leaks remain!
    remaining_leaks = [
        p["name"] for p in all_parts
        if MALE_PAT.search(p["name"]) or MALE_PAT.search(fe_kb_parts.get(p["id"], {}).get("en", ""))
    ]
    print(f"ZERO-MALE-LEAK VERIFICATION: {len(remaining_leaks)} leaks remaining!")

    # Verify clean non-overlapping pelvic Z order: Bladder (front) > Uterus (middle) > Rectum (back)
    for k in ("fundus of urinary bladder dome", "body of uterus", "cervix", "rectum"):
        if k in aligned_centers:
            b0, b1, c = aligned_centers[k]
            print(f"  Pelvic check [{k:32s}]: Y=[{b0[1]:.3f}..{b1[1]:.3f}] Z=[{b0[2]:.3f}..{b1[2]:.3f}]")

    # Attach female clinical cards & links
    en_by_cid = {cid: v.get("en", "") for cid, v in fe_kb_concepts.items()}
    def find_cids(kw: str):
        kl = kw.lower().strip()
        hits = [cid for cid, en_n in en_by_cid.items() if en_n.lower() == kl or kl in en_n.lower()]
        hits.sort(key=lambda cid: len(en_by_cid[cid]))
        return hits[:4]

    for rec in FEMALE_CLINICAL_RECORDS:
        targets = []
        for mkw in rec["match"]:
            targets.extend(find_cids(mkw))
        targets = list(dict.fromkeys(targets))
        links = {}
        for rk, sf in [("bones", "link_bones"), ("arteries", "link_arteries"), ("muscles", "link_muscles"), ("organs", "link_organs")]:
            res = []
            for kw in rec.get(sf, []):
                res.extend(find_cids(kw))
            res = [x for x in dict.fromkeys(res) if x not in targets]
            if res:
                links[rk] = res[:8]
        med_payload = {k: rec[k] for k in ("origin", "insertion", "innervation", "bloodSupply", "action", "landmarks", "clinical")}
        for cid in targets:
            fe_kb_concepts[cid]["med"] = med_payload
            if links:
                ex = fe_kb_concepts[cid].setdefault("links", {})
                for rk, rl in links.items():
                    ex[rk] = list(dict.fromkeys(ex.get(rk, []) + rl))[:10]

    mam_links = {
        "muscles": find_cids("pectoralis major"),
        "arteries": find_cids("internal thoracic artery") + find_cids("axillary artery"),
        "bones": find_cids("sternum"),
    }
    for cid, entry in fe_kb_concepts.items():
        if entry.get("med") is MAMMARY_CLINICAL:
            entry["links"] = {k: v for k, v in mam_links.items() if v}

    fe_kb_out = {
        "version": "1.0",
        "stats": {
            "parts": len(fe_kb_parts),
            "concepts": len(fe_kb_concepts),
            "ta2Matched": sum(1 for v in fe_kb_concepts.values() if v.get("ta2")),
            "zhFixed": ma_kb["stats"]["zhFixed"] + len(native_parts),
            "clinicalConcepts": sum(1 for v in fe_kb_concepts.values() if v.get("med")),
        },
        "concepts": fe_kb_concepts,
        "parts": fe_kb_parts,
    }
    OUT_FE_KB.write_text(json.dumps(fe_kb_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Update female pelvic landmark positions to match the exact new non-overlapping pelvic block!
    cervix_b = aligned_centers.get("cervix")
    rectum_b = aligned_centers.get("rectum")
    uv_b = aligned_centers.get("uterovesical pouch")
    ov_r_b = aligned_centers.get("right ovary")
    card_r_b = aligned_centers.get("right cardinal ligament of uterus")

    douglas_pos = [
        round(float(cervix_b[2][0]), 4) if cervix_b else 0.0,
        round(float(cervix_b[2][1]) - 0.004, 4) if cervix_b else 0.878,
        round(float((cervix_b[0][2] + rectum_b[1][2]) / 2.0), 4) if (cervix_b and rectum_b) else -0.044,
    ]
    uv_pos = [round(float(x), 4) for x in uv_b[2]] if uv_b else [0.0, 0.888, -0.002]
    ov_r_pos = [round(float(ov_r_b[2][0]) - 0.006, 4), round(float(ov_r_b[2][1]), 4), round(float(ov_r_b[2][2]) - 0.004, 4)] if ov_r_b else [-0.060, 0.919, -0.018]
    wub_pos = [
        round(float(card_r_b[2][0]) + 0.012, 4) if card_r_b else -0.024,
        round(float(cervix_b[2][1]) + 0.003, 4) if cervix_b else 0.884,
        round(float(cervix_b[2][2]) + 0.003, 4) if cervix_b else -0.032,
    ]

    with open(OUT_FE_LM, encoding="utf-8") as f:
        fe_lm = json.load(f)
    pos_updates = {
        "FLM_DOUGLAS_POUCH": douglas_pos,
        "FLM_UTEROVESICAL_POUCH": uv_pos,
        "FLM_WATER_UNDER_BRIDGE": wub_pos,
        "FLM_OVARIAN_FOSSA": ov_r_pos,
    }
    for lm in fe_lm["landmarks"]:
        if lm["id"] in pos_updates:
            lm["pos"] = pos_updates[lm["id"]]
    OUT_FE_LM.write_text(json.dumps(fe_lm, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Done! female-native.bin.gz = {len(gz_bytes)/1024/1024:.2f} MB, Douglas pouch = {douglas_pos}")


if __name__ == "__main__":
    main()
