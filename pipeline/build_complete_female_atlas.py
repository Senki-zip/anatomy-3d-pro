#!/usr/bin/env python3
"""
Build the COMPLETE Full-Body Female Reference Atlas (2,562 binary parts + 31 Z-Anatomy supplements = 2,593 structures):
  - Shares body-0..14.bin(.gz) for all 2,217 non-reproductive full-body BodyParts3D structures
    (296 bones + 402 full-body muscles + 639 arteries + 404 veins + 139 CNS/cranial nerves + full viscera)
  - Removes all 12 male reproductive organs
  - Extracts, transforms, and packs into a single compact chunk (female-native.bin & .bin.gz):
      * 38 HuBMAP Female Reproductive structures (pelvic-anchored between BP3D bladder, rectum, sacrum)
      * 16 HuBMAP Female Mammary/Breast structures (chest-anchored via BP3D sternum -> dedicated 'mammary' system)
      *  8 HuBMAP Female Pregnancy structures (pelvic-anchored, toggleable)
      * 283 HuBMAP Female Brain Subdivision structures (cranial-anchored to BP3D cerebrum, toggleable)
  - Builds merged trilingual medical-kb-female.json (male full-body KB + female reproductive/mammary/pregnancy/brain KB)
  - Builds merged landmarks-female.json (all 721 0.05mm snapped bony landmarks + pharyngeal/piriform/Morison +
    Douglas pouch, uterovesical pouch, water-under-bridge, ovarian fossa + all 31 Z-Anatomy supplements!)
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
MA_KB = MODELS / "medical-kb.json"
MA_LM = MODELS / "landmarks.json"
TA2_CSV = BASE / "assets/raw/z-anatomy/TA2.csv"

OUT_FE_ATLAS = MODELS / "atlas-female.json"
OUT_FE_KB = MODELS / "medical-kb-female.json"
OUT_FE_LM = MODELS / "landmarks-female.json"
OUT_FE_BIN = MODELS / "female-native.bin"
OUT_FE_GZ = MODELS / "female-native.bin.gz"

from build_female_kb import FEMALE_ZH_EXACT, FEMALE_CLINICAL_RECORDS, norm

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
    if base in FEMALE_ZH_EXACT:
        z = FEMALE_ZH_EXACT[base]
        return f"{prefix}{z}" if prefix and not z.startswith(prefix) else z
    nk = norm(en_name)
    if nk in FEMALE_ZH_EXACT:
        z = FEMALE_ZH_EXACT[nk]
        return f"{prefix}{z}" if prefix and not z.startswith(prefix) else z
    return en_name


def load_chunk_bytes(chunks):
    out = {}
    for ci, ch in enumerate(chunks):
        p = MODELS / Path(ch["url"]).name
        if p.exists():
            out[ci] = p.read_bytes()
        else:
            gz = MODELS / Path(ch["gzip"]).name
            out[ci] = gzip.decompress(gz.read_bytes())
    return out


def align_offset(buf_len: int, align: int = 4) -> int:
    rem = buf_len % align
    return 0 if rem == 0 else (align - rem)


def main():
    with open(MA_ATLAS, encoding="utf-8") as f:
        ma = json.load(f)
    with open(MA_KB, encoding="utf-8") as f:
        ma_kb = json.load(f)
    with open(MA_LM, encoding="utf-8") as f:
        ma_lm = json.load(f)
    with open(RAW_FE, encoding="utf-8") as f:
        fe = json.load(f)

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

    # 1. Start from ALL BodyParts3D parts EXCEPT male reproductive system (12 parts)!
    kept_parts = [p for p in ma["parts"] if p["system"] != "reproductive"]
    kept_ids = {p["id"] for p in kept_parts}
    print(f"Kept BodyParts3D full-body parts (male reproductive removed): {len(kept_parts)}/{len(ma['parts'])}")

    # Keep only concepts whose elements still exist in kept_parts
    kept_concepts = []
    for c in ma["concepts"]:
        els = [eid for eid in c["elements"] if eid in kept_ids]
        if els:
            kept_concepts.append({"id": c["id"], "name": c["name"], "elements": els})

    # 2. Compute exact local transforms from HuBMAP Female space -> BodyParts3D space
    # (a) Pelvic transform: place HuBMAP uterus/vagina/ovaries/ligaments dead-center between BP3D bladder & rectum!
    # BP3D bladder center=[-0.0008, 0.8880, -0.0076], rectum center=[0.0046, 0.8937, -0.0576] -> target uterus=[0.000, 0.896, -0.032]
    # FE uterus center=[-0.0065, 0.8291, -0.0587], FE bladder z=-0.0352, FE rectum z=-0.1216
    fe_pelvis_pivot = np.array([-0.0065, 0.8291, -0.0587], dtype=float)
    bp_pelvis_target = np.array([0.0000, 0.8960, -0.0320], dtype=float)
    pelvis_scale = np.array([0.96, 0.96, 0.78], dtype=float)

    def xform_pelvis(v: np.ndarray) -> np.ndarray:
        return (v - fe_pelvis_pivot) * pelvis_scale + bp_pelvis_target

    # (b) Mammary/Breast transform: anchor via Sternum center!
    # BP3D sternum center=[0.0002, 1.3128, +0.0895]; FE sternum center=[0.0050, 1.2501, -0.0066]
    fe_chest_pivot = np.array([0.0050, 1.2501, -0.0066], dtype=float)
    bp_chest_target = np.array([0.0002, 1.3128, 0.0895], dtype=float)
    chest_scale = np.array([0.96, 0.98, 0.96], dtype=float)

    def xform_chest(v: np.ndarray) -> np.ndarray:
        return (v - fe_chest_pivot) * chest_scale + bp_chest_target

    # (c) Brain 283 subdivisions transform: anchor via Brain bounding box!
    # BP3D head nervous box: min=[-0.0711, 1.5367, -0.1103], max=[0.0697, 1.7086, 0.0855]
    # FE brain box:          min=[-0.0686, 1.5036, -0.1549], max=[0.0678, 1.6497, 0.0121]
    fe_brain_parts = [p for p in fe["parts"] if p["system"] == "brain"]
    fe_b0 = np.min([p["bounds"][0] for p in fe_brain_parts], axis=0)
    fe_b1 = np.max([p["bounds"][1] for p in fe_brain_parts], axis=0)
    fe_brain_pivot = (fe_b0 + fe_b1) / 2.0
    bp_brain_target = np.array([-0.0005, 1.628, -0.018], dtype=float)
    brain_scale = np.array([0.98, 0.98, 0.98], dtype=float)

    def xform_brain(v: np.ndarray) -> np.ndarray:
        return (v - fe_brain_pivot) * brain_scale + bp_brain_target

    # 3. Extract & pack selected HuBMAP Female native parts into ONE compact binary chunk (chunk index = 15)!
    fe_chunks = load_chunk_bytes(fe["chunks"])
    out_buf = bytearray()
    native_chunk_idx = len(ma["chunks"])  # 15

    native_parts = []
    native_concepts_map = {}  # cid -> {id, name, elements}
    fe_kb_concepts = json.loads(json.dumps(ma_kb["concepts"]))
    fe_kb_parts = json.loads(json.dumps(ma_kb["parts"]))

    # Remove deleted male reproductive concepts/parts from KB
    for cid in list(fe_kb_concepts.keys()):
        if not any(c["id"] == cid for c in kept_concepts):
            del fe_kb_concepts[cid]
    for pid in list(fe_kb_parts.keys()):
        if pid not in kept_ids:
            del fe_kb_parts[pid]

    selected_native = []
    for p in fe["parts"]:
        pid = p["id"]
        sys_id = p["system"]
        if sys_id == "reproductive":
            selected_native.append((p, "reproductive", xform_pelvis, False))
        elif sys_id == "pregnancy":
            selected_native.append((p, "pregnancy", xform_pelvis, False))
        elif sys_id == "brain":
            selected_native.append((p, "brain", xform_brain, False))
        elif sys_id == "integumentary" and int(pid[4:]) >= 4:
            # HRAF0004..HRAF0019 = 16 detailed female mammary/breast structures!
            selected_native.append((p, "mammary", xform_chest, True))

    print(f"Packing {len(selected_native)} HuBMAP native female meshes into female-native.bin...")
    aligned_centers = {}  # en_name_lower -> (b0, b1, center)

    for p, target_sys, xform_fn, is_mammary in selected_native:
        src_buf = fe_chunks[p["chunk"]]
        vcount = p["vertexCount"]
        icount = p["indexCount"]

        verts = np.frombuffer(src_buf, dtype=np.float32, count=vcount * 3, offset=p["positions"]).reshape(-1, 3).copy()
        norms = np.frombuffer(src_buf, dtype=np.int16, count=vcount * 3, offset=p["normals"]).reshape(-1, 3).copy()
        indices = np.frombuffer(src_buf, dtype=np.uint32, count=icount, offset=p["indices"]).copy()

        # Apply exact anatomical transform
        verts_t = xform_fn(verts.astype(np.float64)).astype(np.float32)

        # Pad & append positions (Float32), normals (Int16), indices (Uint32) with 4-byte alignment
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

    # Write female-native.bin & female-native.bin.gz
    raw_bytes = bytes(out_buf)
    OUT_FE_BIN.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    OUT_FE_GZ.write_bytes(gz_bytes)
    print(f"Wrote {OUT_FE_BIN.name}: {len(raw_bytes)/1024/1024:.2f} MB raw, {len(gz_bytes)/1024/1024:.2f} MB gzip")

    # Assemble complete female atlas!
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
        "scope": f"成年女性满配融合解剖 · {len(all_parts):,} 个主网格 + 31 补充实体",
        "parts": all_parts,
        "concepts": all_concepts,
        "chunks": all_chunks,
        "triangles": total_tris,
    }
    OUT_FE_ATLAS.write_text(json.dumps(fe_atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Attach female clinical records & 3D relation links to fe_kb_concepts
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

    # Link mammary concepts to pectoralis major & internal thoracic artery!
    mam_links = {
        "muscles": find_cids("pectoralis major"),
        "arteries": find_cids("internal thoracic artery") + find_cids("axillary artery"),
        "bones": find_cids("sternum"),
    }
    for cid, entry in fe_kb_concepts.items():
        if entry.get("med") is MAMMARY_CLINICAL:
            entry["links"] = {k: v for k, v in mam_links.items() if v}

    ta2_cnt = sum(1 for v in fe_kb_concepts.values() if v.get("ta2"))
    clin_cnt = sum(1 for v in fe_kb_concepts.values() if v.get("med"))
    fe_kb_out = {
        "version": "1.0",
        "stats": {
            "parts": len(fe_kb_parts),
            "concepts": len(fe_kb_concepts),
            "ta2Matched": ta2_cnt,
            "zhFixed": ma_kb["stats"]["zhFixed"] + len(native_parts),
            "clinicalConcepts": clin_cnt,
        },
        "concepts": fe_kb_concepts,
        "parts": fe_kb_parts,
    }
    OUT_FE_KB.write_text(json.dumps(fe_kb_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 4. Build Complete Female Landmarks:
    # Keep ALL zero-float BodyParts3D landmarks (including 咽隐窝, 梨状隐窝, 肝肾隐窝, 721 snapped bony landmarks!),
    # replace male Rectovesical pouch with exact pelvic-aligned Female Douglas pouch, Uterovesical pouch,
    # Water-under-bridge, Ovarian fossa, AND keep ALL 31 Z-Anatomy supplements!
    cervix_b = aligned_centers.get("cervix")
    uv_b = aligned_centers.get("uterovesical pouch")
    ov_r_b = aligned_centers.get("right ovary")
    card_r_b = aligned_centers.get("right cardinal ligament of uterus")

    # BP3D rectum anterior face is around z=-0.026..-0.058; cervix is around z=-0.048
    douglas_pos = [
        round(float(cervix_b[2][0]), 4) if cervix_b else 0.0,
        round(float(cervix_b[2][1]) - 0.005, 4) if cervix_b else 0.878,
        round(float(cervix_b[0][2]) - 0.006, 4) if cervix_b else -0.054,
    ]
    uv_pos = [round(float(x), 4) for x in uv_b[2]] if uv_b else [0.0, 0.888, -0.015]
    ov_r_pos = [round(float(ov_r_b[2][0]) - 0.006, 4), round(float(ov_r_b[2][1]), 4), round(float(ov_r_b[2][2]) - 0.004, 4)] if ov_r_b else [-0.062, 0.919, -0.031]
    wub_pos = [
        round(float(card_r_b[2][0]) + 0.012, 4) if card_r_b else -0.024,
        round(float(cervix_b[2][1]) + 0.003, 4) if cervix_b else 0.884,
        round(float(cervix_b[2][2]) + 0.003, 4) if cervix_b else -0.045,
    ]

    female_exclusive_lms = [
        {
            "id": "FLM_DOUGLAS_POUCH",
            "zh": "直肠子宫陷凹（Douglas 陷凹 / 道格拉斯窝）",
            "en": "Rectouterine pouch (Pouch of Douglas)",
            "la": "Excavatio rectouterina",
            "ta2": "TA2:3737",
            "aliases": ["直肠子宫陷凹", "道格拉斯窝", "道格拉斯陷凹", "douglas", "pouch of douglas", "后穹窿"],
            "category": "recess",
            "curated": True,
            "pos": douglas_pos,
            "radius": 0.012,
            "recommendedClip": {"sagittal": {"enabled": True, "pos": 0.50, "offsetMm": 0, "flip": False}},
            "recommendedSystems": ["reproductive", "digestive", "urinary", "skeletal"],
            "neighbors": find_cids("cervix") + find_cids("rectum") + find_cids("vagina"),
            "med": {
                "location": "位于女性盆腔内子宫与直肠之间，由腹膜自子宫后面向下覆盖阴道后穹窿后返折至直肠前面形成。",
                "boundaries": "前界：子宫后面、宫颈及阴道后穹窿；后界：直肠前面；两侧界：左右宫骶韧带形成的直肠子宫襞。",
                "relations": "底部紧邻阴道后穹窿，两者之间仅隔极薄的阴道壁与腹膜。",
                "clinical": "女性站立及半卧位时全腹膜腔最低点！宫外孕破裂出血、盆腔炎渗液或腹水最先积聚于此，临床可经阴道后穹窿穿刺（Culdocentesis）快速抽液确诊。",
            },
        },
        {
            "id": "FLM_UTEROVESICAL_POUCH",
            "zh": "膀胱子宫陷凹",
            "en": "Vesicouterine pouch (Uterovesical pouch)",
            "la": "Excavatio vesicouterina",
            "ta2": "TA2:3738",
            "aliases": ["膀胱子宫陷凹", "uterovesical pouch", "vesicouterine pouch"],
            "category": "recess",
            "curated": True,
            "pos": uv_pos,
            "radius": 0.010,
            "recommendedClip": {"sagittal": {"enabled": True, "pos": 0.50, "offsetMm": 0, "flip": False}},
            "recommendedSystems": ["reproductive", "urinary", "skeletal"],
            "neighbors": find_cids("body of uterus") + find_cids("urinary bladder"),
            "med": {
                "location": "位于女性膀胱上面与子宫前壁（峡部）之间的浅腹膜陷凹。",
                "boundaries": "前下界：膀胱顶与体部；后上界：子宫前壁；深度明显浅于直肠子宫陷凹。",
                "relations": "下方即膀胱宫颈间隙，剖宫产术中切开膀胱子宫腹膜反折即可下推膀胱暴露子宫下段。",
                "clinical": "剖宫产手术（子宫下段横切口）及子宫切除术下推膀胱的核心解剖入路标志。",
            },
        },
        {
            "id": "FLM_WATER_UNDER_BRIDGE",
            "zh": "子宫动脉跨输尿管点（“桥下流水”）",
            "en": "Uterine artery crossing ureter (Water under the bridge)",
            "la": "Decussatio arteriae uterinae et ureteris",
            "ta2": "",
            "aliases": ["桥下流水", "子宫动脉输尿管交叉", "water under the bridge"],
            "category": "triangle",
            "curated": True,
            "pos": wub_pos,
            "radius": 0.010,
            "recommendedClip": {"coronal": {"enabled": True, "pos": 0.50, "offsetMm": 18, "flip": False}},
            "recommendedSystems": ["reproductive", "urinary", "arterial"],
            "neighbors": find_cids("cervix") + find_cids("cardinal ligament"),
            "med": {
                "location": "位于子宫颈外侧约 2 cm、子宫主韧带深处的输尿管隧道内。",
                "boundaries": "子宫动脉自上方横跨（“桥”），输尿管自后下方斜行穿向膀胱（“流水”）。",
                "relations": "紧贴宫颈阴道部外侧与阴道穹窿外侧，是妇产科盆腔手术最著名的高危解剖交叉点。",
                "clinical": "子宫全切术及产后大出血结扎子宫动脉时极易误伤或误扎输尿管，必须紧贴宫颈壁钳夹并辨明输尿管蠕动。",
            },
        },
        {
            "id": "FLM_OVARIAN_FOSSA",
            "zh": "卵巢窝（右侧 · Waldeyer 窝）",
            "en": "Right ovarian fossa",
            "la": "Fossa ovarica dextra",
            "ta2": "TA2:3509",
            "aliases": ["卵巢窝", "ovarian fossa"],
            "category": "recess",
            "curated": True,
            "pos": ov_r_pos,
            "radius": 0.012,
            "recommendedClip": {"sagittal": {"enabled": True, "pos": 0.50, "offsetMm": 45, "flip": False}},
            "recommendedSystems": ["reproductive", "arterial", "venous", "skeletal"],
            "neighbors": find_cids("right ovary") + find_cids("hip bone"),
            "med": {
                "location": "位于小骨盆侧壁髂总动脉分叉处（髂外动脉与髂内动脉夹角）内的浅凹，容纳未产妇卵巢。",
                "boundaries": "前上界：髂外血管与闭锁脐动脉；后界：输尿管与髂内动脉。",
                "relations": "窝底腹膜外紧贴闭孔神经、闭孔动脉与静脉走行。",
                "clinical": "卵巢肿瘤或盆腔炎症累及卵巢窝深面闭孔神经时，可引起大腿内侧放射性疼痛。",
            },
        },
    ]

    # Merge female exclusive landmarks + all non-male-specific BodyParts3D landmarks (incl. 咽隐窝, 梨状隐窝, 721 snapped bony landmarks!)
    shared_lms = [lm for lm in ma_lm["landmarks"] if lm["id"] != "LM_RECTOVESICAL_POUCH"]
    all_fe_lms = female_exclusive_lms + shared_lms

    fe_lm_out = {
        "version": "1.0",
        "stats": {
            "curatedLandmarks": sum(1 for x in all_fe_lms if x.get("curated")),
            "zaLandmarks": sum(1 for x in all_fe_lms if not x.get("curated")),
            "totalLandmarks": len(all_fe_lms),
            "supplementalMeshes": len(ma_lm["supplements"]),
        },
        "landmarks": all_fe_lms,
        "supplements": ma_lm["supplements"],
    }
    OUT_FE_LM.write_text(json.dumps(fe_lm_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Clean up the 15 redundant old incomplete female-0..14.bin(.gz) files to save ~94 MB!
    removed = 0
    for i in range(15):
        for ext in (".bin", ".bin.gz"):
            fp = MODELS / f"female-{i}{ext}"
            if fp.exists():
                fp.unlink()
                removed += 1

    print("\n=== COMPLETE FULL-BODY FEMALE FUSION SUMMARY ===")
    print(f"Total female binary parts: {len(all_parts)} (+ {len(ma_lm['supplements'])} Z-Anatomy supplements = {len(all_parts) + len(ma_lm['supplements'])} total!)")
    print(f"Total female concepts: {len(all_concepts)}, triangles: {total_tris:,}")
    print(f"Total female landmarks: {len(all_fe_lms)} ({fe_lm_out['stats']['curatedLandmarks']} curated + {fe_lm_out['stats']['zaLandmarks']} 0.05mm snapped bony)")
    print(f"Cleaned up {removed} redundant old female-0..14 chunks!")
    print(f"Sizes: atlas-female.json={OUT_FE_ATLAS.stat().st_size/1024:.1f}KB, female-native.bin.gz={len(gz_bytes)/1024/1024:.2f}MB, landmarks-female.json={OUT_FE_LM.stat().st_size/1024:.1f}KB")


if __name__ == "__main__":
    main()
