"""Dataset curation, anti-leakage validation-set freezing, and iterative train-only expansion.

Builds `data/dataset_clean/` (`nc: 1`, `names: ['cola']`), permanently freezes the
human-GT-only validation set (`data/dataset_clean/valid/`), enforces strict MD5 +
64-bit dHash (including horizontal flip) + source-ID anti-leakage checks against
`data/test_videos/leakage_hashes.json`, and supports iterative `train/`-only
internet dataset expansion for Stage 2+.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ORIG_DIR = REPO_ROOT / "data" / "dataset"
DATA_CLEAN_DIR = REPO_ROOT / "data" / "dataset_clean"
EXTERNAL_DIR = REPO_ROOT / "data" / "external_sources"
TEST_HASHES_PATH = REPO_ROOT / "data" / "test_videos" / "leakage_hashes.json"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_BOX_AREA_NORM = 0.002  # 0.2% of image area

# ---------------------------------------------------------------------------
# Curated Audit Lists for Original `data/dataset/`
# ---------------------------------------------------------------------------

# Verified clean original valid/ stems (matching prefix before `_jpg.rf.`)
ORIG_VALID_KEEP_PREFIXES: set[str] = {
    # Clean in-hand Coca-Cola cans (6)
    "in_hand_occluded_ddg_0015",
    "in_hand_occluded_ddg_0031",
    "in_hand_occluded_ddg_0036",
    "in_hand_occluded_ddg_0038",
    "in_hand_occluded_ddg_0044",
    "in_hand_occluded_wikimedia_0042",
    # Clean standalone / multi-can Coca-Cola cans (19)
    "target_product_ddg_0003",
    "target_product_ddg_0005",
    "target_product_ddg_0006",
    "target_product_ddg_0014",
    "target_product_ddg_0017",
    "target_product_ddg_0028",
    "target_product_ddg_0029",
    "target_product_ddg_0046",
    "target_product_ddg_0049",
    "target_product_ddg_0057",
    "target_product_ddg_0058",
    "target_product_ddg_0060",
    "target_product_ddg_0083",
    "target_product_wikimedia_0003",
    "target_product_wikimedia_0007",
    "target_product_wikimedia_0008",
    "target_product_wikimedia_0011",
    "target_product_wikimedia_0012",
    "target_product_wikimedia_0035",
    # Clean retail/scene/hand hard negatives (18)
    "hard_negatives_hf_0001",
    "hard_negatives_hf_0003",
    "hard_negatives_hf_0015",
    "hard_negatives_wikimedia_0003",
    "hard_negatives_wikimedia_0005",
    "hard_negatives_wikimedia_0013",
    "hard_negatives_wikimedia_0027",
    "hard_negatives_wikimedia_0033",
    "hard_negatives_wikimedia_0035",
    "in_hand_occluded_wikimedia_0003",
    "in_hand_occluded_wikimedia_0033",
    "retail_context_wikimedia_0002",
    "retail_context_wikimedia_0003",
    "retail_context_wikimedia_0010",
    "retail_context_wikimedia_0013",
    "retail_context_wikimedia_0014",
    "retail_context_wikimedia_0023",
    "retail_context_wikimedia_0033",
}

# Explicit audit removal reasons for original valid/
ORIG_VALID_REMOVE_REASONS: dict[str, str] = {
    "hard_negatives_wikimedia_0037": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0046": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0047": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0049": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0053": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0060": "off_domain_bag_clutter",
    "in_hand_occluded_ddg_0005": "unbranded_red_can_ambiguous",
    "in_hand_occluded_ddg_0009": "unbranded_silver_can_ambiguous",
    "in_hand_occluded_ddg_0013": "unbranded_silver_can_ambiguous",
    "in_hand_occluded_wikimedia_0008": "off_domain_old_map_empty_label",
    "in_hand_occluded_wikimedia_0011": "off_domain_vintage_painting_empty_label",
    "in_hand_occluded_wikimedia_0017": "off_domain_building_empty_label",
    "in_hand_occluded_wikimedia_0020": "off_domain_person_trophy_empty_label",
    "in_hand_occluded_wikimedia_0021": "off_domain_vintage_ad_empty_label",
    "in_hand_occluded_wikimedia_0029": "mislabeled_pepsi_can_as_cola",
    "in_hand_occluded_wikimedia_0037": "off_domain_vintage_cow_drawing",
    "in_hand_occluded_wikimedia_0046": "unbranded_silver_can_tops_11boxes",
    "retail_context_wikimedia_0034": "off_domain_vintage_postcard",
    "retail_context_wikimedia_0039": "off_domain_19c_bw_drawing",
    "target_product_ddg_0071": "positive_prefixed_unlabeled_beverage_aisle",
    "target_product_ddg_0074": "beer_cans_tuborg_carlsberg_noise",
    "target_product_ddg_0084": "positive_prefixed_unlabeled_cola_racks",
    "target_product_wikimedia_0027": "generic_3d_blue_R_cans_mislabeled",
    "target_product_wikimedia_0029": "glass_cup_not_can_empty_label",
}

# Explicit noisy / non-cola / crowd / mislabeled train/ prefixes to exclude
ORIG_TRAIN_EXCLUDE_PREFIXES: dict[str, str] = {
    "in_hand_occluded_ddg_0022": "test_video_leakage",
    "target_product_ddg_0033": "near_duplicate_of_valid_target_product_ddg_0058",
    "target_product_ddg_0055": "near_duplicate_of_valid_target_product_ddg_0029",
    # Crowd / non-cola / trash noise
    "target_product_ddg_0065": "crowd_137_non_cola_juice_cans",
    "target_product_ddg_0061": "crowd_120_beer_cans",
    "in_hand_occluded_wikimedia_0049": "crowd_75_craft_beer_cans",
    "target_product_ddg_0068": "crowd_59_cider_beer_cans",
    "target_product_ddg_0064": "crowd_44_beer_cans",
    "target_product_ddg_0067": "crowd_40_tiny_topshelf_unlabeled_cartons",
    "in_hand_occluded_wikimedia_0016": "crowd_33_crushed_trash_cans",
    "in_hand_occluded_wikimedia_0022": "crowd_30_crushed_trash_cans",
    "target_product_ddg_0080": "crowd_18_mixed_juice_aisle",
    "target_product_ddg_0073": "mixed_fanta_sprite_cola_rack",
    "target_product_ddg_0079": "generic_blue_yellow_can_tops",
    "target_product_ddg_0063": "generic_colorful_energy_juice_cans",
    # Mislabeled non-cola cans & non-can images in train positives
    "in_hand_occluded_ddg_0000": "unbranded_blue_can",
    "in_hand_occluded_ddg_0006": "unbranded_silver_can",
    "in_hand_occluded_ddg_0010": "unbranded_silver_can",
    "in_hand_occluded_ddg_0011": "unbranded_green_can",
    "in_hand_occluded_ddg_0014": "unbranded_white_can",
    "in_hand_occluded_ddg_0016": "unbranded_silver_can",
    "in_hand_occluded_ddg_0017": "unbranded_yellow_can",
    "in_hand_occluded_ddg_0018": "unbranded_silver_can",
    "in_hand_occluded_ddg_0019": "unbranded_silver_can",
    "in_hand_occluded_ddg_0020": "unbranded_silver_can",
    "in_hand_occluded_ddg_0021": "unbranded_silver_can",
    "in_hand_occluded_ddg_0024": "unbranded_silver_can",
    "in_hand_occluded_ddg_0025": "unbranded_silver_can",
    "in_hand_occluded_ddg_0026": "unbranded_silver_can",
    "in_hand_occluded_ddg_0027": "unbranded_silver_can",
    "in_hand_occluded_ddg_0028": "unbranded_silver_can",
    "in_hand_occluded_ddg_0029": "unbranded_silver_can",
    "in_hand_occluded_wikimedia_0038": "non_cola_fanta_thumbsup_cans",
    "in_hand_occluded_wikimedia_0043": "off_domain_crowd_small_box",
    "in_hand_occluded_wikimedia_0044": "off_domain_crowd_tiny_box",
    "in_hand_occluded_wikimedia_0045": "non_cola_purple_soda_can",
    "in_hand_occluded_wikimedia_0047": "non_cola_lemon_soda_can",
    "in_hand_occluded_wikimedia_0048": "non_cola_lime_soda_can",
    "in_hand_occluded_wikimedia_0050": "non_cola_japanese_blue_soda_can",
    "in_hand_occluded_wikimedia_0051": "non_cola_tab_eggnog_cans",
    # Retail context containing unlabeled Coca-Cola cooler or vintage B&W
    "retail_context_wikimedia_0020": "contains_unlabeled_cocacola_cooler",
    "retail_context_wikimedia_0027": "off_domain_vintage_bw_store",
    "retail_context_wikimedia_0030": "off_domain_vintage_bw_store",
    # Off-domain museum/vintage hard negatives
    "hard_negatives_wikimedia_0038": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0039": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0040": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0041": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0042": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0043": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0044": "off_domain_vintage_print",
    "hard_negatives_wikimedia_0045": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0048": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0050": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0051": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0052": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0054": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0055": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0056": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0057": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0058": "off_domain_museum_statue",
    "hard_negatives_wikimedia_0059": "off_domain_museum_statue",
}

# Verified human-GT Open Images V7 `Tin can` (`/m/02jnhm`) Coca-Cola cans for frozen valid/
OI_VAL_COLA_IDS: list[str] = [
    "4f7d053dae54f52e",
    "7a9c003d88a84d8b",
    "ba8b5e3639ebc833",
    "db3dd25c07ec318a",
]
OI_TEST_COLA_IDS: list[str] = [
    "0f4036ef99eb11d7",
    "23369d7a99731b63",
    "4084f85a1c096efa",
    "528174c7334d8f03",
    "5791f8f8ae4ca01e",
    "623b6c4fb6fdfdab",
    "6875f351224b1562",
    "710da835b42be60f",
    "855808d6566049cc",
    "95d927b803efd670",
    "9d347946e8a06b03",
    "cc56f6b6b52a0b6a",
    "db4f050bbbf77a89",
    "e9c6e3e9876a04e1",
    "f1a43c363f1cacda",
    "f8423ffbae9c2bc6",
    "fa0a97536b407182",
]

# Verified human-GT Open Images V7 non-cola beverage can hard negatives for frozen valid/
OI_VAL_HARDNEG_IDS: list[str] = [
    "13cf6bf7a6614f07",  # red Japanese coffee can
    "1b2caa903ca364a0",  # red Dr Pepper can
    "34a492cbd64e7740",  # Red Bull can in hand
    "5d243c8b853294f6",  # shelf of Boost & Red Bull cans (incl. red can)
    "7a7e0a47485441b3",  # Bundaberg cans
    "bb33be1dbb069801",  # Red Bull can
    "e42cf4a7d4f8fc92",  # Mountain Dew cans
    "f2502da756e59e5f",  # Stockholm beer can
]
OI_TEST_HARDNEG_IDS: list[str] = [
    "09a28cda2295d785",  # red, silver, blue Red Bull cans
    "1ef4500c6c7a1536",  # red & blue Red Bull cans shelf
    "1f3ca3ca05b965d6",  # red non-cola cans
    "22aa40cd91b4c259",  # beverage cans in fridge
    "23965186d92c7b23",  # Monster, Red Bull, Rockstar cans
    "5370bbe2b9812ad5",  # Red Bull can in hand
    "75e543ab88b345cb",  # Pepsi, Mirinda, red Arabic soda can
    "79586d7c53529b29",  # red Suntory Boss coffee can
    "99e8f6519a3517f8",  # Pepsi Max can
    "ba1738621ba41edf",  # can held in hand
    "ee9f80a7475690f3",  # silver aluminum can tops
    "fd18021793814aa6",  # red Vimto soda can
]

# Verified full-can Coca-Cola images from nullHawk/pepsi-coke (test/ + valid/) for frozen valid/
NH_VALID_COLA_STEMS: set[str] = {
    "10608059_756337147755744_1283456693_n",
    "10623946_627288937390336_2139453859_n",
    "136",
    "159111098_3695265553886888_7215816037334354019_n",
    "163765808_505411633956519_1956410910330639526_n",
    "17663675_202491376911552_8923078785490747392_n",
    "182539833_849933772612450_9094235497799465083_n",
    "196873302_307447494256275_412481761965092767_n",
    "21",
    "22794555_287865465041781_2104544364565889024_n",
    "260162981_1041022506457375_1325005447250182951_n",
    "260477215_449342516626251_9097956017342733272_n",
    "261599031_349475423611340_3705170382309771482_n-webp",
    "42804976_1885025071604508_3240350186720824202_n",
    "10349823_507821235985974_2048167490_n",
    "10540293_1455608694704905_2016533278_n",
    "11374328_1163686803647858_468633880_n",
    "14596891_1809809052570795_7060712087554621440_n",
    "15623802_1643012739337484_2346587006013800448_n",
    "173124002_296981701951301_8341459077306775242_n",
    "185087930_199058152058606_2270296902139427315_n",
    "20226021_1640822789275775_8513284002885402624_n",
    "56549566_1670930946384116_2817463046890467096_n",
    "salman-sidheek-MOuMUQ-I6_Q-unsplash",
}

# Visually verified human-GT Open Images V7 train Coca-Cola cans (78 images) & red non-cola hard negatives (65 images)
OI_TRAIN_VERIFIED_COLA_IDS: list[str] = [
    "00a5dbacb0654efd", "00c264246b5c4df5", "03caac31986a9877", "0470b0014a293ff1",
    "0610a22906562e44", "065472b7e579692c", "072025b3db9dee8b", "0c554abbd2e98668",
    "0de3c11b38fa7feb", "13dd047b40867f18", "14559388aea1279b", "17f681daacb62f09",
    "197fa50b30d91fe8", "1ca538edaf0e0c06", "256790e4e38eeae4", "29e67fd83bb473cd",
    "2ca82e3a63019858", "302003d016584cde", "335b6aef3b14a269", "3679c5511a49a176",
    "36ad0ef50defe16c", "3946729c0fab69a1", "40d57823797497a1", "4545dd9e031e21a5",
    "4867a2859e6307f1", "4cda839e745b2339", "54b91a65ead0ffdb", "5564d1d0c986a2c2",
    "572b0212079ae1f9", "58db5c1b0173c3e1", "5b115f0acd564371", "5b88b1aeece3bb6a",
    "5c73bbff90dffd3a", "5d323206e1beaee4", "60e47f347edfaa70", "64216ddeae6c962e",
    "6b2b054dad96a1c2", "6c62add3d0f9ac77", "6fa4a51d88b7a5d2", "71df8ed21b1fbf80",
    "72016ec8d2f1d79c", "73f16e718f9ffab8", "76319d51caf217aa", "792709d73e7f4ad7",
    "7a307639fc428f84", "7bd2450b3006ad5c", "82f8abe14d662c25", "83beb8a3ac79172b",
    "8bb8ea9e0686cd46", "8e5df23729d85568", "9daa4473f3178eda", "9fcecd86edc91dbe",
    "a5b04033dd0ab5ba", "ae89a41a0d5e4ecd", "b4d38f2e1778a91b", "b6f5b8cd3014b785",
    "bde428759340ccee", "ce4c1cf7fd39a405", "d2e4efc34cede86f", "d2e781a070004a16",
    "d4f2e8f824acf019", "d8c98bcd5f2f75ba", "da666745afeffa07", "e2aff42524ac7d3f",
    "e84cfb2281026445", "e9a1c3a570c6593b", "eb1befe4b510fcc8", "ed59dd0829511de8",
    "ee657df68fd2eaed", "f1d8d891d810d5dc", "f2cb343415454c1d", "f8929bb5ea3b055a",
    "f8acaf762d81a2c3", "f985a2472ba132f4", "f986a6f0df077fa3", "fbc184e4e6edfca0",
    "fc0d4bf4481f2821", "fe338878183f40e3",
]
OI_TRAIN_RED_HARDNEG_IDS: list[str] = [
    "00045e4a23d19cff", "0046829c64a21c0b", "008c0116989c3edd", "016aa0f5b312e108",
    "01891d494c112c64", "02f77acc134c3849", "032fb57ac302c875", "046ae617dfb8076e",
    "0673a09f8320a362", "0932b8849163d667", "11d49ce863a81a69", "120bd2bc5529e375",
    "139724dfc11279f7", "139843859c37a108", "160aa6fbd3834490", "1cc46c9b98313bb7",
    "1cf0cec0961f0084", "1e247c82292e3359", "1f72e40b3083117f", "201a62e768c41c6c",
    "2a4493da55e51833", "2a8ed849c9009f59", "301668e27f9354b8", "32c9015d497dc184",
    "351df940f08bf064", "35855482e0c057e7", "4073c3c06272f1e4", "4aed99d39681b20c",
    "4b3a44fc94d60dde", "54a6c4d8fb8cac56", "54d28c5e0824a301", "55096d74bf5f3e7a",
    "57d1c78858d0fe50", "59f074aa8b7861d5", "5cada65eb389cd02", "5fd8baba57d323d6",
    "65b8b53d83267473", "69e64398715a8bf9", "6fa741eaf378c7ab", "768eef86cfc99d4e",
    "84034710e4977a73", "88b13914bcf92599", "9385dfd6a3873d3c", "9843b7197817b1d6",
    "98742a9dafb7e08a", "9947b2bef155d647", "ac4cca260ec75976", "b0eed97b6bcff825",
    "b19dea6deb3f64e2", "b91b21dc674fae77", "bdfe316649b3a816", "c166666a7216292b",
    "ced9ecb271f0d9db", "cedc20b9ce3ff1b0", "d023c9a910e431a1", "d7c0a6f1f977e3c0",
    "d8c151d9d6e70ddc", "d9a8f4323ec0b3db", "dfedd2bd7b132ac5", "e5da5e36453c3197",
    "eb4363cae6646eb8", "f4cfeea560a311f2", "f87065caaa04dab0", "f943845733c47aaf",
    "fe2f51ed151aab30",
]


# ---------------------------------------------------------------------------
# Hashing & Anti-Leakage Utilities (aligned with scripts/run_stage_eval.py)
# ---------------------------------------------------------------------------


def compute_dhash64(gray_img: np.ndarray) -> int:
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hash_image_bytes(raw: bytes) -> tuple[str, str, int, int] | None:
    md5_hex = hashlib.md5(raw).hexdigest()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    dh = compute_dhash64(img)
    dh_flip = compute_dhash64(cv2.flip(img, 1))
    return md5_hex, sha256_hex, dh, dh_flip


def hash_image_file(path: Path) -> tuple[str, str, int, int] | None:
    return hash_image_bytes(path.read_bytes())


def normalize_stem(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"_jpg\.rf\.[0-9a-fA-F]+$", "", stem)
    stem = re.sub(r"_png\.rf\.[0-9a-fA-F]+$", "", stem)
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    return stem.lower()


def load_test_leakage_index(test_hashes_path: Path) -> tuple[set[str], list[int], set[str]]:
    data = json.loads(test_hashes_path.read_text(encoding="utf-8"))
    md5s: set[str] = set(str(x) for x in data.get("all_md5s", []))
    dhashes: list[int] = [int(x) for x in data.get("all_dhashes", [])]
    for vrec in data.get("videos", []):
        for frec in vrec.get("frames", []):
            md5s.add(str(frec["md5"]))
            dhashes.append(int(frec["dhash64"]))
            if "dhash64_hflip" in frec:
                dhashes.append(int(frec["dhash64_hflip"]))
    source_ids: set[str] = set(str(x) for x in data.get("source_ids", []))
    source_ids.update(str(x) for x in data.get("source_urls", []))
    return md5s, list(set(dhashes)), source_ids


def is_test_leaked(
    md5_hex: str,
    dh: int,
    dh_flip: int,
    test_md5s: set[str],
    test_dhashes: list[int],
    source_tag: str = "",
    test_sources: set[str] | None = None,
) -> bool:
    if md5_hex in test_md5s:
        return True
    if test_sources and source_tag and source_tag in test_sources:
        return True
    for td in test_dhashes:
        if (dh ^ td).bit_count() <= 8 or (dh_flip ^ td).bit_count() <= 8:
            return True
    return False


def overlaps_hash_bank(
    md5_hex: str,
    dh: int,
    dh_flip: int,
    bank_md5s: set[str],
    bank_dhashes: list[int],
    max_dist: int = 6,
) -> bool:
    if md5_hex in bank_md5s:
        return True
    for bh in bank_dhashes:
        if (dh ^ bh).bit_count() <= max_dist or (dh_flip ^ bh).bit_count() <= max_dist:
            return True
    return False


def filter_and_remap_yolo_lines(
    raw_lines: list[str],
    keep_classes: set[int] = {0},
    min_area: float = MIN_BOX_AREA_NORM,
) -> tuple[list[str], int, int]:
    """Keep only `keep_classes` mapped to class 0, dropping tiny/invalid boxes."""
    kept: list[str] = []
    dropped_cls = 0
    dropped_tiny = 0
    for line in raw_lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        if cls_id not in keep_classes:
            dropped_cls += 1
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        if bw <= 0 or bh <= 0 or bw > 1.05 or bh > 1.05:
            continue
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        if (bw * bh) < min_area:
            dropped_tiny += 1
            continue
        kept.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return kept, dropped_cls, dropped_tiny


def verify_zero_leakage(clean_dir: Path, test_hashes_path: Path) -> dict[str, int]:
    test_md5s, test_dhashes, _ = load_test_leakage_index(test_hashes_path)

    def _scan(split: str) -> list[tuple[str, str, int, int, str]]:
        out: list[tuple[str, str, int, int, str]] = []
        img_dir = clean_dir / split / "images"
        if not img_dir.is_dir():
            return out
        for p in sorted(img_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                res = hash_image_file(p)
                if res is not None:
                    out.append((res[0], res[1], res[2], res[3], normalize_stem(p.name)))
        return out

    train_items = _scan("train")
    valid_items = _scan("valid")

    train_md5 = {x[0] for x in train_items}
    train_dh = [x[2] for x in train_items]
    train_stems = {x[4] for x in train_items}

    tv_overlap = 0
    for md5_hex, _, dh, dh_flip, stem in valid_items:
        if (
            md5_hex in train_md5
            or stem in train_stems
            or any((dh ^ th).bit_count() <= 6 or (dh_flip ^ th).bit_count() <= 6 for th in train_dh)
        ):
            tv_overlap += 1

    tt_overlap = sum(
        1 for md5_hex, _, dh, dh_flip, _ in train_items if is_test_leaked(md5_hex, dh, dh_flip, test_md5s, test_dhashes)
    )
    vt_overlap = sum(
        1 for md5_hex, _, dh, dh_flip, _ in valid_items if is_test_leaked(md5_hex, dh, dh_flip, test_md5s, test_dhashes)
    )

    counts = {
        "train_valid_overlap": tv_overlap,
        "train_test_video_overlap": tt_overlap,
        "valid_test_video_overlap": vt_overlap,
    }
    if any(v != 0 for v in counts.values()):
        raise AssertionError(f"Anti-leakage check failed: {counts}")
    return counts


def verify_valid_frozen(clean_dir: Path) -> None:
    manifest_path = clean_dir / "valid_freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen valid manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {rec["filename"]: rec["sha256"] for rec in manifest["images"]}
    actual_files = sorted(
        p for p in (clean_dir / "valid" / "images").iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if len(actual_files) != len(expected):
        raise AssertionError(
            f"Frozen valid/ count changed! Expected {len(expected)}, found {len(actual_files)}"
        )
    for p in actual_files:
        if p.name not in expected:
            raise AssertionError(f"Unexpected file in frozen valid/: {p.name}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha != expected[p.name]:
            raise AssertionError(f"Checksum mismatch in frozen valid/: {p.name}")


# ---------------------------------------------------------------------------
# Open Images V7 & External Helpers
# ---------------------------------------------------------------------------


def ensure_openimages_val_and_test() -> Path:
    oi_dir = EXTERNAL_DIR / "openimages_v7"
    oi_dir.mkdir(parents=True, exist_ok=True)
    downloads = [
        ("val_bbox.csv", "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv"),
        ("test_bbox.csv", "https://storage.googleapis.com/openimages/2018_04/test/test-annotations-bbox.csv"),
    ]
    for fname, url in downloads:
        dst = oi_dir / fname
        if not dst.is_file():
            print(f"[OI] Downloading {fname}...")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            dst.write_bytes(r.content)
    return oi_dir


def load_oi_boxes_by_label(
    csv_path: Path,
    label_ids: set[str],
    exclude_group_of: bool = False,
    exclude_depiction: bool = False,
) -> dict[str, dict[str, list[tuple[float, float, float, float]]]]:
    out: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {lb: {} for lb in label_ids}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lb = row["LabelName"]
            if lb in label_ids:
                if exclude_group_of and row.get("IsGroupOf", "0") == "1":
                    continue
                if exclude_depiction and row.get("IsDepiction", "0") == "1":
                    continue
                out[lb].setdefault(row["ImageID"], []).append(
                    (float(row["XMin"]), float(row["YMin"]), float(row["XMax"]), float(row["YMax"]))
                )
    return out


def fetch_oi_images(split_s3: str, image_ids: list[str], cache_dir: Path, max_workers: int = 12) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()

    def _get(iid: str) -> tuple[str, Path | None]:
        dst = cache_dir / f"{iid}.jpg"
        if dst.is_file() and dst.stat().st_size > 0:
            return iid, dst
        url = f"https://s3.amazonaws.com/open-images-dataset/{split_s3}/{iid}.jpg"
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=20)
                if r.status_code == 200 and len(r.content) > 500:
                    dst.write_bytes(r.content)
                    return iid, dst
            except requests.RequestException:
                time.sleep(0.5 * (attempt + 1))
        return iid, None

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        results = list(ex.map(_get, image_ids))
    return {iid: p for iid, p in results if p is not None}


def ensure_nullhawk_files(prefixes_needed: list[str] | None = None, splits: tuple[str, ...] = ("valid", "test")) -> Path:
    from huggingface_hub import HfApi

    nh_dir = EXTERNAL_DIR / "nullhawk_pepsi_coke"
    nh_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files("nullHawk/pepsi-coke", repo_type="dataset")
    to_fetch: list[str] = []
    for sp in splits:
        for f in files:
            if not (f.startswith(f"{sp}/images/") or f.startswith(f"{sp}/labels/")):
                continue
            if prefixes_needed is None or any(Path(f).name.startswith(pref) for pref in prefixes_needed):
                to_fetch.append(f)

    sess = requests.Session()
    base = "https://huggingface.co/datasets/nullHawk/pepsi-coke/resolve/main/"

    def _get(rel: str) -> bool:
        dst = nh_dir / rel
        if dst.is_file() and dst.stat().st_size > 0:
            return True
        for attempt in range(4):
            try:
                r = sess.get(base + rel, timeout=20)
                if r.status_code == 200:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(r.content)
                    return True
                if r.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
            except requests.RequestException:
                time.sleep(0.8 * (attempt + 1))
        return False

    missing = [f for f in to_fetch if not (nh_dir / f).is_file()]
    if missing:
        print(f"[NH] Fetching {len(missing)} missing files from nullHawk/pepsi-coke...")
        with ThreadPoolExecutor(max_workers=10) as ex:
            list(ex.map(_get, missing))
    return nh_dir


# ---------------------------------------------------------------------------
# Step 2A: Curate & Permanently Freeze `data/dataset_clean/`
# ---------------------------------------------------------------------------


def curate_and_freeze(force_refreeze: bool = False) -> dict[str, Any]:
    manifest_path = DATA_CLEAN_DIR / "valid_freeze_manifest.json"
    if manifest_path.is_file() and not force_refreeze:
        raise RuntimeError(
            f"Frozen valid manifest already exists at {manifest_path}. "
            "Refusing to overwrite frozen valid/. Use --force-refreeze only before Stage 1."
        )

    if DATA_CLEAN_DIR.exists():
        shutil.rmtree(DATA_CLEAN_DIR)
    for sp in ("train", "valid"):
        (DATA_CLEAN_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (DATA_CLEAN_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    test_md5s, test_dhashes, test_sources = load_test_leakage_index(TEST_HASHES_PATH)

    audit_log: dict[str, Any] = {
        "valid_orig_kept": [],
        "valid_orig_removed": [],
        "valid_external_added": [],
        "train_orig_kept": 0,
        "train_orig_removed": [],
    }

    # --- 1. Curate original valid/ + freeze supplement ---
    valid_md5s: set[str] = set()
    valid_dhashes: list[int] = []
    valid_stems: set[str] = set()
    valid_manifest_records: list[dict[str, Any]] = []

    def _add_valid_item(
        img_bytes: bytes,
        out_stem: str,
        yolo_lines: list[str],
        source: str,
        category: str,
    ) -> bool:
        res = hash_image_bytes(img_bytes)
        if res is None:
            return False
        md5_hex, sha256_hex, dh, dh_flip = res
        if is_test_leaked(md5_hex, dh, dh_flip, test_md5s, test_dhashes):
            return False
        if overlaps_hash_bank(md5_hex, dh, dh_flip, valid_md5s, valid_dhashes, max_dist=5):
            return False

        # Save as .jpg consistently
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return False
        out_name = f"{out_stem}.jpg"
        dst_img = DATA_CLEAN_DIR / "valid" / "images" / out_name
        dst_lbl = DATA_CLEAN_DIR / "valid" / "labels" / f"{out_stem}.txt"
        dst_img.write_bytes(img_bytes if out_stem.endswith(".jpg") else img_bytes)
        # Re-read exact written bytes for sha256
        written_bytes = dst_img.read_bytes()
        sha256_final = hashlib.sha256(written_bytes).hexdigest()
        md5_final = hashlib.md5(written_bytes).hexdigest()
        dst_lbl.write_text(("\n".join(yolo_lines) + "\n") if yolo_lines else "", encoding="utf-8")

        valid_md5s.add(md5_final)
        valid_dhashes.append(dh)
        valid_dhashes.append(dh_flip)
        valid_stems.add(normalize_stem(out_name))
        valid_manifest_records.append(
            {
                "filename": out_name,
                "source": source,
                "category": category,
                "boxes": len(yolo_lines),
                "md5": md5_final,
                "sha256": sha256_final,
                "dhash64": dh,
                "dhash64_hflip": dh_flip,
            }
        )
        return True

    # 1A. Audited original valid/
    orig_valid_imgs = sorted((DATA_ORIG_DIR / "valid" / "images").iterdir())
    for p in orig_valid_imgs:
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        prefix = p.name.split("_jpg.rf")[0]
        if prefix not in ORIG_VALID_KEEP_PREFIXES:
            reason = ORIG_VALID_REMOVE_REASONS.get(prefix, "audited_noise")
            audit_log["valid_orig_removed"].append({"file": p.name, "reason": reason})
            continue
        lbl_p = DATA_ORIG_DIR / "valid" / "labels" / f"{p.stem}.txt"
        raw_lines = lbl_p.read_text(encoding="utf-8").splitlines() if lbl_p.is_file() else []
        kept_lines, _, _ = filter_and_remap_yolo_lines(raw_lines, keep_classes={0}, min_area=0.0005)
        cat = "positive_cola" if kept_lines else "hard_negative"
        if _add_valid_item(p.read_bytes(), p.stem, kept_lines, "original_dataset_valid_audited", cat):
            audit_log["valid_orig_kept"].append({"file": p.name, "boxes": len(kept_lines), "category": cat})

    # 1B. Open Images V7 val+test verified human-GT Coca-Cola cans + non-cola beverage can hard negatives
    oi_dir = ensure_openimages_val_and_test()
    oi_val_boxes = load_oi_boxes_by_label(
        oi_dir / "val_bbox.csv", {"/m/02jnhm"}, exclude_group_of=True, exclude_depiction=True
    )["/m/02jnhm"]
    oi_test_boxes = load_oi_boxes_by_label(
        oi_dir / "test_bbox.csv", {"/m/02jnhm"}, exclude_group_of=True, exclude_depiction=True
    )["/m/02jnhm"]

    val_imgs_map = fetch_oi_images("validation", OI_VAL_COLA_IDS + OI_VAL_HARDNEG_IDS, oi_dir / "val_tincan_cache")
    test_imgs_map = fetch_oi_images("test", OI_TEST_COLA_IDS + OI_TEST_HARDNEG_IDS, oi_dir / "test_tincan" / "images")

    for split_tag, ids, imgs_map, box_map, is_pos in [
        ("val", OI_VAL_COLA_IDS, val_imgs_map, oi_val_boxes, True),
        ("test", OI_TEST_COLA_IDS, test_imgs_map, oi_test_boxes, True),
        ("val", OI_VAL_HARDNEG_IDS, val_imgs_map, oi_val_boxes, False),
        ("test", OI_TEST_HARDNEG_IDS, test_imgs_map, oi_test_boxes, False),
    ]:
        for iid in ids:
            p = imgs_map.get(iid)
            if p is None:
                continue
            yolo_lines = []
            if is_pos:
                for x1, y1, x2, y2 in box_map.get(iid, []):
                    xc, yc, bw, bh = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                    if bw * bh >= 0.0005:
                        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            cat = "positive_cola" if is_pos else "hard_negative"
            stem = f"oi_{split_tag}_{'cola' if is_pos else 'hardneg'}_{iid}"
            if _add_valid_item(p.read_bytes(), stem, yolo_lines, f"openimages_v7_{split_tag}", cat):
                audit_log["valid_external_added"].append({"file": f"{stem}.jpg", "source": f"openimages_v7_{split_tag}", "boxes": len(yolo_lines)})

    # 1C. nullHawk/pepsi-coke verified full-can Coca-Cola cans + Pepsi hard negatives
    nh_dir = ensure_nullhawk_files(splits=("valid", "test"))
    for sp in ("test", "valid"):
        for p in sorted((nh_dir / sp / "images").iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            if p.stem.split("_jpg.rf")[0] not in NH_VALID_COLA_STEMS:
                continue
            lbl_p = nh_dir / sp / "labels" / f"{p.stem}.txt"
            raw_lines = lbl_p.read_text(encoding="utf-8").splitlines() if lbl_p.is_file() else []
            # In nullHawk/pepsi-coke, class 0 = Coca-Cola (verified visually)
            kept_lines, _, _ = filter_and_remap_yolo_lines(raw_lines, keep_classes={0}, min_area=0.0005)
            if not kept_lines:
                continue
            stem = f"nh_{sp}_cola_{p.stem.split('_jpg.rf')[0]}"
            if _add_valid_item(p.read_bytes(), stem, kept_lines, f"nullhawk_pepsi_coke_{sp}", "positive_cola"):
                audit_log["valid_external_added"].append({"file": f"{stem}.jpg", "source": f"nullhawk_pepsi_coke_{sp}", "boxes": len(kept_lines)})

    # Add 15 Pepsi hard negatives (class 1 in nullHawk valid -> empty label for cola)
    pepsi_added = 0
    for p in sorted((nh_dir / "valid" / "images").iterdir()):
        if pepsi_added >= 15:
            break
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        lbl_p = nh_dir / "valid" / "labels" / f"{p.stem}.txt"
        raw_lines = lbl_p.read_text(encoding="utf-8").splitlines() if lbl_p.is_file() else []
        has_c0 = any(l.strip().startswith("0 ") for l in raw_lines)
        has_c1 = any(l.strip().startswith("1 ") for l in raw_lines)
        if has_c1 and not has_c0:
            stem = f"nh_valid_pepsi_hardneg_{p.stem.split('_jpg.rf')[0]}"
            if _add_valid_item(p.read_bytes(), stem, [], "nullhawk_pepsi_coke_valid_pepsi", "hard_negative"):
                audit_log["valid_external_added"].append({"file": f"{stem}.jpg", "source": "nullhawk_pepsi_coke_valid_pepsi", "boxes": 0})
                pepsi_added += 1

    # Write permanent freeze manifest
    freeze_payload = {
        "frozen": True,
        "nc": 1,
        "names": ["cola"],
        "total_images": len(valid_manifest_records),
        "positive_images": sum(1 for r in valid_manifest_records if r["boxes"] > 0),
        "hard_negative_images": sum(1 for r in valid_manifest_records if r["boxes"] == 0),
        "total_boxes": sum(r["boxes"] for r in valid_manifest_records),
        "images": valid_manifest_records,
    }
    manifest_path.write_text(json.dumps(freeze_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- 2. Curate original train/ (Stage 1 clean single-class baseline) ---
    train_md5s: set[str] = set()
    train_dhashes: list[int] = []
    train_kept = 0
    train_boxes = 0
    train_pos_imgs = 0
    train_neg_imgs = 0

    for p in sorted((DATA_ORIG_DIR / "train" / "images").iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        prefix = p.name.split("_jpg.rf")[0]
        if prefix in ORIG_TRAIN_EXCLUDE_PREFIXES:
            audit_log["train_orig_removed"].append({"file": p.name, "reason": ORIG_TRAIN_EXCLUDE_PREFIXES[prefix]})
            continue

        raw_bytes = p.read_bytes()
        res = hash_image_bytes(raw_bytes)
        if res is None:
            audit_log["train_orig_removed"].append({"file": p.name, "reason": "corrupt_image"})
            continue
        md5_hex, _, dh, dh_flip = res

        if is_test_leaked(md5_hex, dh, dh_flip, test_md5s, test_dhashes):
            audit_log["train_orig_removed"].append({"file": p.name, "reason": "test_video_leakage"})
            continue
        if (
            normalize_stem(p.name) in valid_stems
            or overlaps_hash_bank(md5_hex, dh, dh_flip, valid_md5s, valid_dhashes, max_dist=6)
        ):
            audit_log["train_orig_removed"].append({"file": p.name, "reason": "valid_split_overlap"})
            continue
        if overlaps_hash_bank(md5_hex, dh, dh_flip, train_md5s, train_dhashes, max_dist=3):
            audit_log["train_orig_removed"].append({"file": p.name, "reason": "intra_train_duplicate"})
            continue

        lbl_p = DATA_ORIG_DIR / "train" / "labels" / f"{p.stem}.txt"
        raw_lines = lbl_p.read_text(encoding="utf-8").splitlines() if lbl_p.is_file() else []
        kept_lines, dropped_cls, dropped_tiny = filter_and_remap_yolo_lines(raw_lines, keep_classes={0})

        # Positive-prefixed images (`target_product_*`, `in_hand_occluded_*`) with 0 remaining boxes are unlabeled clutter
        is_hard_neg_prefix = prefix.startswith("hard_negatives_") or prefix.startswith("retail_context_")
        if not kept_lines and not is_hard_neg_prefix:
            audit_log["train_orig_removed"].append(
                {
                    "file": p.name,
                    "reason": f"positive_prefixed_empty_or_tiny_only(dropped_cls={dropped_cls},dropped_tiny={dropped_tiny})",
                }
            )
            continue

        (DATA_CLEAN_DIR / "train" / "images" / p.name).write_bytes(raw_bytes)
        (DATA_CLEAN_DIR / "train" / "labels" / f"{p.stem}.txt").write_text(
            ("\n".join(kept_lines) + "\n") if kept_lines else "", encoding="utf-8"
        )
        train_md5s.add(md5_hex)
        train_dhashes.append(dh)
        train_dhashes.append(dh_flip)
        train_kept += 1
        train_boxes += len(kept_lines)
        if kept_lines:
            train_pos_imgs += 1
        else:
            train_neg_imgs += 1

    audit_log["train_orig_kept"] = train_kept

    # Write data.yaml
    data_yaml = {
        "path": str(DATA_CLEAN_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "nc": 1,
        "names": ["cola"],
    }
    (DATA_CLEAN_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    leakage_counts = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
    verify_valid_frozen(DATA_CLEAN_DIR)

    report = {
        "stage": "stage_1_curate_freeze",
        "train": {"total": train_kept, "positive_images": train_pos_imgs, "hard_negative_images": train_neg_imgs, "boxes": train_boxes},
        "valid_frozen": {
            "total": freeze_payload["total_images"],
            "positive_images": freeze_payload["positive_images"],
            "hard_negative_images": freeze_payload["hard_negative_images"],
            "boxes": freeze_payload["total_boxes"],
        },
        "leakage_check": leakage_counts,
        "audit": audit_log,
    }
    (DATA_CLEAN_DIR / "curation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------------------
# Train-Only Expansion Helpers (Stage 2 & Stage 3+)
# ---------------------------------------------------------------------------


def _load_existing_hash_banks() -> tuple[set[str], list[int], set[str], set[str], list[int], set[str]]:
    def _scan(split: str) -> tuple[set[str], list[int], set[str]]:
        md5s: set[str] = set()
        dhs: list[int] = []
        stems: set[str] = set()
        for p in sorted((DATA_CLEAN_DIR / split / "images").iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                res = hash_image_file(p)
                if res is not None:
                    md5s.add(res[0])
                    dhs.append(res[2])
                    dhs.append(res[3])
                    stems.add(normalize_stem(p.name))
        return md5s, dhs, stems

    t_md5, t_dh, t_stems = _scan("train")
    v_md5, v_dh, v_stems = _scan("valid")
    return t_md5, t_dh, t_stems, v_md5, v_dh, v_stems


def _download_oi_train_csv(oi_dir: Path) -> Path:
    dst = oi_dir / "oidv6_train_tincan_beer_juice.csv"
    if dst.is_file() and dst.stat().st_size > 1000:
        return dst
    url = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
    print(f"[OI] Streaming & filtering {url} to extract Tin can / Beer / Juice annotations...")
    targets = {"/m/02jnhm", "/m/01599", "/m/01z1kdw"}
    kept_rows = 0
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        lines_iter = (line.decode("utf-8", "ignore") for line in r.iter_lines())
        header = next(lines_iter)
        with open(dst, "w", encoding="utf-8", newline="") as out_f:
            out_f.write(header + "\n")
            for line in lines_iter:
                # Quick substring filter before CSV parse for high speed
                if "/m/02jnhm" in line or "/m/01599" in line or "/m/01z1kdw" in line:
                    parts = line.split(",")
                    if len(parts) > 2 and parts[2] in targets:
                        out_f.write(line + "\n")
                        kept_rows += 1
    print(f"[OI] Filtered {kept_rows} rows -> {dst}")
    return dst


def _is_red_cola_crop(bgr_img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> bool:
    """Heuristic color check on a tight crop (used ONLY to filter Open Images Tin cans; GT box stays human!)."""
    h, w = bgr_img.shape[:2]
    ix1, iy1 = max(0, int(x1 * w)), max(0, int(y1 * h))
    ix2, iy2 = min(w, int(x2 * w)), min(h, int(y2 * h))
    if ix2 - ix1 < 12 or iy2 - iy1 < 12:
        return False
    crop = bgr_img[iy1:iy2, ix1:ix2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 90, 50), (10, 255, 255))
    red2 = cv2.inRange(hsv, (168, 90, 50), (180, 255, 255))
    red_ratio = float(np.count_nonzero(red1 | red2)) / float(crop.shape[0] * crop.shape[1])
    return red_ratio >= 0.25


def expand_stage2(stage1_weights: Path, conf_thresh: float = 0.55) -> dict[str, Any]:
    """Expand ONLY `data/dataset_clean/train/` with external internet datasets & hard negatives."""
    verify_valid_frozen(DATA_CLEAN_DIR)
    test_md5s, test_dhashes, _ = load_test_leakage_index(TEST_HASHES_PATH)
    t_md5, t_dh, t_stems, v_md5, v_dh, v_stems = _load_existing_hash_banks()

    from ultralytics import YOLO

    verifier = YOLO(str(stage1_weights))

    added_counts: dict[str, int] = {
        "oi_test_val_hardneg": 0,
        "oi_train_tincan_cola": 0,
        "oi_train_hardneg_cans_juice_beer": 0,
        "nullhawk_train_cola_cans": 0,
        "nullhawk_train_pepsi_hardneg": 0,
        "web_hardneg_cans": 0,
        "web_cola_positives": 0,
    }

    def _try_add_train(
        raw_bytes: bytes,
        stem: str,
        yolo_lines: list[str],
        bucket: str,
    ) -> bool:
        res = hash_image_bytes(raw_bytes)
        if res is None:
            return False
        md5_hex, _, dh, dh_flip = res
        if is_test_leaked(md5_hex, dh, dh_flip, test_md5s, test_dhashes):
            return False
        if normalize_stem(stem) in v_stems or overlaps_hash_bank(md5_hex, dh, dh_flip, v_md5, v_dh, max_dist=6):
            return False
        if normalize_stem(stem) in t_stems or overlaps_hash_bank(md5_hex, dh, dh_flip, t_md5, t_dh, max_dist=4):
            return False

        (DATA_CLEAN_DIR / "train" / "images" / f"{stem}.jpg").write_bytes(raw_bytes)
        (DATA_CLEAN_DIR / "train" / "labels" / f"{stem}.txt").write_text(
            ("\n".join(yolo_lines) + "\n") if yolo_lines else "", encoding="utf-8"
        )
        t_md5.add(md5_hex)
        t_dh.append(dh)
        t_dh.append(dh_flip)
        t_stems.add(normalize_stem(stem))
        added_counts[bucket] += 1
        return True

    # 1. Add ALL remaining Open Images val + test non-cola Tin cans as hard negatives!
    oi_dir = ensure_openimages_val_and_test()
    oi_val_tincans = load_oi_boxes_by_label(oi_dir / "val_bbox.csv", {"/m/02jnhm"})["/m/02jnhm"]
    oi_test_tincans = load_oi_boxes_by_label(oi_dir / "test_bbox.csv", {"/m/02jnhm"})["/m/02jnhm"]
    val_cola_set = set(OI_VAL_COLA_IDS) | {"6e5d0aa967cd01b9", "e5beacfe16a58387"}
    test_cola_set = set(OI_TEST_COLA_IDS) | {"3a4f946a42648db4", "64c4ce3079fce934", "833c4f7da4bc2e96"}

    rem_val_hn = [k for k in sorted(oi_val_tincans) if k not in val_cola_set and k not in set(OI_VAL_HARDNEG_IDS)]
    rem_test_hn = [k for k in sorted(oi_test_tincans) if k not in test_cola_set and k not in set(OI_TEST_HARDNEG_IDS)]
    val_hn_map = fetch_oi_images("validation", rem_val_hn, oi_dir / "val_tincan_cache")
    test_hn_map = fetch_oi_images("test", rem_test_hn, oi_dir / "test_tincan" / "images")
    for iid, p in list(val_hn_map.items()) + list(test_hn_map.items()):
        _try_add_train(p.read_bytes(), f"oi_vt_hardneg_{iid}", [], "oi_test_val_hardneg")

    # 2. Stream Open Images V7 `train` Tin can + Beer + Juice
    oi_train_csv = _download_oi_train_csv(oi_dir)
    oi_tr = load_oi_boxes_by_label(oi_train_csv, {"/m/02jnhm", "/m/01599", "/m/01z1kdw"})
    tr_tin = oi_tr["/m/02jnhm"]
    tr_beer = [iid for iid in sorted(oi_tr["/m/01599"]) if iid not in tr_tin][:200]
    tr_juice = [iid for iid in sorted(oi_tr["/m/01z1kdw"]) if iid not in tr_tin][:200]

    # Fetch verified OI train positives + red hard negatives + non-red Tin cans + Beer/Juice
    tin_ids = sorted(tr_tin.keys())
    tin_map = fetch_oi_images("train", tin_ids, oi_dir / "train_tincan_cache", max_workers=16)
    hardneg_map = fetch_oi_images("train", tr_beer + tr_juice, oi_dir / "train_hardneg_cache", max_workers=16)

    # 2A. Add 78 visually verified human-GT Coca-Cola can images!
    for iid in OI_TRAIN_VERIFIED_COLA_IDS:
        p = tin_map.get(iid)
        if p is None:
            continue
        raw = p.read_bytes()
        boxes = [b for b in tr_tin.get(iid, []) if (b[2] - b[0]) * (b[3] - b[1]) >= MIN_BOX_AREA_NORM]
        if not boxes:
            continue
        yolo_lines = [
            f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {(x2-x1):.6f} {(y2-y1):.6f}"
            for x1, y1, x2, y2 in boxes
        ]
        _try_add_train(raw, f"oi_train_cola_{iid}", yolo_lines, "oi_train_tincan_cola")

    # 2B. Add 65 visually verified red non-cola hard negatives (Dr Pepper, Red Bull, Fanta, Beer, etc.)!
    for iid in OI_TRAIN_RED_HARDNEG_IDS:
        p = tin_map.get(iid)
        if p is None:
            continue
        _try_add_train(p.read_bytes(), f"oi_train_red_hn_{iid}", [], "oi_train_hardneg_cans_juice_beer")

    # 2C. Add up to 200 pure non-red Tin can hard negatives
    verified_skip = set(OI_TRAIN_VERIFIED_COLA_IDS) | set(OI_TRAIN_RED_HARDNEG_IDS)
    nonred_added = 0
    for iid, p in sorted(tin_map.items()):
        if nonred_added >= 200:
            break
        if iid in verified_skip:
            continue
        raw = p.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gt_boxes = tr_tin.get(iid, [])
        if any(_is_red_cola_crop(bgr, *b) for b in gt_boxes):
            continue
        if _try_add_train(raw, f"oi_train_tincan_hn_{iid}", [], "oi_train_hardneg_cans_juice_beer"):
            nonred_added += 1

    # 2D. Add up to 150 Beer & Juice hard negatives
    bev_added = 0
    for iid, p in sorted(hardneg_map.items()):
        if bev_added >= 150:
            break
        raw = p.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        preds = verifier.predict(bgr, imgsz=1024, conf=0.50, verbose=False)[0]
        if preds.boxes is not None and len(preds.boxes) > 0:
            xyxyn = preds.boxes.xyxyn.cpu().numpy()
            if any(_is_red_cola_crop(bgr, *b) for b in xyxyn):
                continue
        if _try_add_train(raw, f"oi_train_bev_hn_{iid}", [], "oi_train_hardneg_cans_juice_beer"):
            bev_added += 1

    # 3. Filter nullHawk/pepsi-coke `train` split:
    #    - `c1` (Pepsi) -> clean hard negatives
    #    - `c0` (Coca-Cola) -> keep strictly red-dominant can-proportioned boxes (rejects dark-brown bottles & wide text logos)
    nh_dir = ensure_nullhawk_files(splits=("train",))
    for p in sorted((nh_dir / "train" / "images").iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        lbl_p = nh_dir / "train" / "labels" / f"{p.stem}.txt"
        if not lbl_p.is_file():
            continue
        raw_lines = [l.strip() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        has_c0 = any(l.startswith("0 ") for l in raw_lines)
        has_c1 = any(l.startswith("1 ") for l in raw_lines)
        raw = p.read_bytes()

        if has_c1 and not has_c0:
            _try_add_train(raw, f"nh_train_pepsi_hn_{p.stem.split('_jpg.rf')[0]}", [], "nullhawk_train_pepsi_hardneg")
        elif has_c0 and not has_c1:
            kept_lines, _, _ = filter_and_remap_yolo_lines(raw_lines, keep_classes={0})
            if not kept_lines or len(kept_lines) > 12:
                continue
            bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            all_ok = True
            for l in kept_lines:
                _, xc, yc, bw, bh = map(float, l.split())
                px_w, px_h = bw * w, bh * h
                ar = px_w / max(px_h, 1.0)
                if ar > 1.55 or ar < 0.35 or (bw * bh) < 0.008:
                    all_ok = False
                    break
                x1, y1 = max(0.0, xc - bw / 2), max(0.0, yc - bh / 2)
                x2, y2 = min(1.0, xc + bw / 2), min(1.0, yc + bh / 2)
                if not _is_red_cola_crop(bgr, x1, y1, x2, y2):
                    all_ok = False
                    break
            if all_ok:
                _try_add_train(raw, f"nh_train_cola_{p.stem.split('_jpg.rf')[0]}", kept_lines, "nullhawk_train_cola_cans")

    # 4. Web Hard Negatives (non-cola juice/sparkling/energy cans)
    _collect_web_hardneg_and_shelf_positives(verifier, _try_add_train, added_counts, collect_pos=False)

    leakage_counts = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
    verify_valid_frozen(DATA_CLEAN_DIR)

    total_train = len(list((DATA_CLEAN_DIR / "train" / "images").iterdir()))
    report = {
        "stage": "stage_2_expand",
        "added": added_counts,
        "train_total": total_train,
        "leakage_check": leakage_counts,
    }
    (DATA_CLEAN_DIR / "expansion_stage2_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def _collect_web_hardneg_and_shelf_positives(
    verifier: Any,
    try_add_fn: Any,
    added_counts: dict[str, int],
    collect_pos: bool = True,
) -> None:
    """Collect verified train-only web hard negatives (sparkling juice/beer/energy cans) and shelf Coca-Cola positives."""
    try:
        from ddgs import DDGS
    except ImportError:
        return

    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (compatible; RetailVisionResearch/1.0)"})

    hardneg_queries = [
        "sparkling juice cans colorful supermarket",
        "fanta sprite pepsi cans shelf",
        "red bull monster energy drink cans",
        "aluminum beer cans supermarket shelf",
    ]
    for q_idx, query in enumerate(hardneg_queries):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(query, max_results=20))
        except Exception:
            continue
        for r_idx, item in enumerate(results):
            if added_counts["web_hardneg_cans"] >= 60:
                break
            url = str(item.get("image") or "")
            if not url:
                continue
            try:
                resp = sess.get(url, timeout=8)
                if resp.status_code != 200 or len(resp.content) < 5000:
                    continue
                bgr = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or min(bgr.shape[:2]) < 300:
                    continue
                # Ensure no confident Coca-Cola can present (skip ambiguous mixed cola shelves)
                preds = verifier.predict(bgr, imgsz=1024, conf=0.55, verbose=False)[0]
                if preds.boxes is not None and len(preds.boxes) > 0:
                    xyxyn = preds.boxes.xyxyn.cpu().numpy()
                    if any(_is_red_cola_crop(bgr, *b) for b in xyxyn):
                        continue
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    try_add_fn(enc.tobytes(), f"web_hn_{q_idx}_{r_idx}", [], "web_hardneg_cans")
            except Exception:
                continue
        time.sleep(1.0)

    if not collect_pos:
        return

    pos_queries = [
        "coca cola cans refrigerator cooler shelf",
        "holding coca cola can in hand",
        "coca cola 330ml can supermarket",
    ]
    for q_idx, query in enumerate(pos_queries):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.images(query, max_results=25))
        except Exception:
            continue
        for r_idx, item in enumerate(results):
            if added_counts["web_cola_positives"] >= 50:
                break
            url = str(item.get("image") or "")
            if not url:
                continue
            try:
                resp = sess.get(url, timeout=8)
                if resp.status_code != 200 or len(resp.content) < 5000:
                    continue
                bgr = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or min(bgr.shape[:2]) < 300:
                    continue
                preds = verifier.predict(bgr, imgsz=1024, conf=0.72, verbose=False)[0]
                if preds.boxes is None or len(preds.boxes) == 0:
                    continue
                xyxyn = preds.boxes.xyxyn.cpu().numpy()
                lines: list[str] = []
                for x1, y1, x2, y2 in xyxyn:
                    bw, bh = float(x2 - x1), float(y2 - y1)
                    if bw * bh < MIN_BOX_AREA_NORM or bw / max(bh, 1e-6) > 1.8:
                        continue
                    if not _is_red_cola_crop(bgr, float(x1), float(y1), float(x2), float(y2)):
                        continue
                    xc, yc = float(x1 + x2) / 2.0, float(y1 + y2) / 2.0
                    lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                if not lines:
                    continue
                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    try_add_fn(enc.tobytes(), f"web_pos_{q_idx}_{r_idx}", lines, "web_cola_positives")
            except Exception:
                continue
        time.sleep(1.0)


def replace_valid_groupof() -> dict[str, Any]:
    """Non-destructively replace the 5 IsGroupOf==1 valid/ positives with verified IsGroupOf==0 cans."""
    val_img_dir = DATA_CLEAN_DIR / "valid" / "images"
    val_lbl_dir = DATA_CLEAN_DIR / "valid" / "labels"
    train_img_dir = DATA_CLEAN_DIR / "train" / "images"
    manifest_path = DATA_CLEAN_DIR / "valid_freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Freeze manifest not found: {manifest_path}")

    defective_files = {
        "oi_val_cola_db3dd25c07ec318a.jpg",
        "oi_test_cola_e9c6e3e9876a04e1.jpg",
        "oi_test_cola_855808d6566049cc.jpg",
        "oi_test_cola_710da835b42be60f.jpg",
        "oi_test_cola_95d927b803efd670.jpg",
    }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    kept_records = [r for r in manifest.get("images", []) if r["filename"] not in defective_files]
    removed = []
    for fname in sorted(defective_files):
        img_p = val_img_dir / fname
        lbl_p = val_lbl_dir / f"{Path(fname).stem}.txt"
        if img_p.is_file():
            img_p.unlink()
            removed.append(fname)
        if lbl_p.is_file():
            lbl_p.unlink()

    # Build anti-leakage & cross-split dedup banks
    test_md5s, test_dhashes, test_sources = load_test_leakage_index(TEST_HASHES_PATH)
    train_md5s: set[str] = set()
    train_dhashes: list[int] = []
    train_stems: set[str] = set()
    for p in train_img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hres = hash_image_file(p)
            if hres:
                train_md5s.add(hres[0])
                train_dhashes.append(hres[2])
            train_stems.add(normalize_stem(p.name))

    valid_md5s: set[str] = set()
    valid_dhashes: list[int] = []
    valid_stems: set[str] = set()
    for p in val_img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hres = hash_image_file(p)
            if hres:
                valid_md5s.add(hres[0])
                valid_dhashes.append(hres[2])
            valid_stems.add(normalize_stem(p.name))

    oi_dir = ensure_openimages_val_and_test()
    oi_val_boxes = load_oi_boxes_by_label(
        oi_dir / "val_bbox.csv", {"/m/02jnhm"}, exclude_group_of=True, exclude_depiction=True
    )["/m/02jnhm"]
    oi_train_csv = oi_dir / "oidv6_train_tincan_beer_juice.csv"
    oi_train_boxes = (
        load_oi_boxes_by_label(oi_train_csv, {"/m/02jnhm"}, exclude_group_of=True, exclude_depiction=True)["/m/02jnhm"]
        if oi_train_csv.is_file()
        else {}
    )

    def _to_yolo(boxes_list: list[tuple[float, float, float, float]], x_min_filter: float = 0.0) -> list[str]:
        out_l = []
        for x1, y1, x2, y2 in boxes_list:
            xc, yc, bw, bh = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
            if xc >= x_min_filter and bw * bh >= 0.0005:
                out_l.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        return out_l

    # 5 visually verified IsGroupOf==0, IsDepiction==0 single-can Coca-Cola replacements
    replacements: list[tuple[str, Path, list[str], str]] = [
        (
            "oi_val_cola_0804e479f3848a5a",
            oi_dir / "val_tincan_cache" / "0804e479f3848a5a.jpg",
            _to_yolo(oi_val_boxes.get("0804e479f3848a5a", [])),
            "openimages_v7_val",
        ),
        (
            "oi_val_cola_6e5d0aa967cd01b9",
            oi_dir / "val_tincan_cache" / "6e5d0aa967cd01b9.jpg",
            _to_yolo(oi_val_boxes.get("6e5d0aa967cd01b9", []), x_min_filter=0.5),
            "openimages_v7_val",
        ),
        (
            "oi_val_cola_e5beacfe16a58387",
            oi_dir / "val_tincan_cache" / "e5beacfe16a58387.jpg",
            _to_yolo(oi_val_boxes.get("e5beacfe16a58387", []), x_min_filter=0.7),
            "openimages_v7_val",
        ),
        (
            "nh_valid_cola_10724869_1475404122737784_1844574564_n",
            EXTERNAL_DIR / "nullhawk_pepsi_coke" / "valid" / "images" / "10724869_1475404122737784_1844574564_n_jpg.rf.f44a63298875e984630235259bd549c9.jpg",
            [
                l.strip()
                for l in (
                    EXTERNAL_DIR / "nullhawk_pepsi_coke" / "valid" / "labels" / "10724869_1475404122737784_1844574564_n_jpg.rf.f44a63298875e984630235259bd549c9.txt"
                ).read_text(encoding="utf-8").splitlines()
                if l.strip()
            ],
            "nullhawk_pepsi_coke_valid",
        ),
        (
            "oi_train_cola_valid_1bcc580ad0df7e92",
            oi_dir / "train_tincan_cache" / "1bcc580ad0df7e92.jpg",
            _to_yolo(oi_train_boxes.get("1bcc580ad0df7e92", [])),
            "openimages_v7_train_single_instance",
        ),
    ]

    added = []
    for stem, src_path, yolo_lines, src_tag in replacements:
        if not src_path.is_file() or not yolo_lines:
            continue
        raw = src_path.read_bytes()
        hres = hash_image_bytes(raw)
        if hres is None:
            continue
        md5_h, sha_h, dh, dhf = hres
        norm = normalize_stem(stem)
        if is_test_leaked(md5_h, dh, dhf, test_md5s, test_dhashes, stem, test_sources):
            raise AssertionError(f"Replacement leaked test video: {stem}")
        if norm in train_stems or overlaps_hash_bank(md5_h, dh, dhf, train_md5s, train_dhashes, max_dist=6):
            raise AssertionError(f"Replacement overlapped train/: {stem}")
        if norm in valid_stems or overlaps_hash_bank(md5_h, dh, dhf, valid_md5s, valid_dhashes, max_dist=6):
            raise AssertionError(f"Replacement overlapped valid/: {stem}")
        dst_img = val_img_dir / f"{stem}.jpg"
        dst_lbl = val_lbl_dir / f"{stem}.txt"
        dst_img.write_bytes(raw)
        dst_lbl.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        valid_md5s.add(md5_h)
        valid_dhashes.append(dh)
        valid_stems.add(norm)
        kept_records.append(
            {
                "filename": dst_img.name,
                "source": src_tag,
                "category": "positive_cola",
                "boxes": len(yolo_lines),
                "md5": md5_h,
                "sha256": sha_h,
                "dhash64": int(dh),
                "dhash64_hflip": int(dhf),
            }
        )
        added.append({"filename": dst_img.name, "source": src_tag, "boxes": len(yolo_lines)})

    kept_records.sort(key=lambda r: r["filename"])
    freeze_payload = {
        "frozen": True,
        "nc": 1,
        "names": ["cola"],
        "is_group_of_filtered": True,
        "total_images": len(kept_records),
        "positive_images": sum(1 for r in kept_records if r["boxes"] > 0),
        "hard_negative_images": sum(1 for r in kept_records if r["boxes"] == 0),
        "total_boxes": sum(r["boxes"] for r in kept_records),
        "images": kept_records,
    }
    manifest_path.write_text(json.dumps(freeze_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    verify_valid_frozen(DATA_CLEAN_DIR)
    leakage = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
    return {
        "removed": removed,
        "added": added,
        "total_images": freeze_payload["total_images"],
        "positive_images": freeze_payload["positive_images"],
        "hard_negative_images": freeze_payload["hard_negative_images"],
        "total_boxes": freeze_payload["total_boxes"],
        "leakage_check": leakage,
    }


def fix_valid_gt_defects() -> dict[str, Any]:
    """Non-destructively replace the 4 visually verified GT-defective valid/ images.

    Enforces SPEC.md Section 3.3 invariants (a)-(e):
      (a) Zero MD5/dHash/stem/source overlap vs remaining valid/, train/, and test_videos/.
      (b) IsGroupOf==0, IsDepiction==0, bw*bh>=0.0005, class 0, non-empty/empty labels.
      (c) Visually verified replacements (2 positives + 2 hard negatives) fixed prior to scoring.
      (d) Idempotency guard + `gt_defects_fixed: true` in valid_freeze_manifest.json.
      (e) Runs verify_valid_frozen() + verify_zero_leakage().
    """
    val_img_dir = DATA_CLEAN_DIR / "valid" / "images"
    val_lbl_dir = DATA_CLEAN_DIR / "valid" / "labels"
    train_img_dir = DATA_CLEAN_DIR / "train" / "images"
    manifest_path = DATA_CLEAN_DIR / "valid_freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing frozen manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("gt_defects_fixed") is True:
        verify_valid_frozen(DATA_CLEAN_DIR)
        leakage = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
        return {"already_applied": True, "gt_defects_fixed": True, "leakage_check": leakage}

    defective_files = {
        "oi_test_hardneg_22aa40cd91b4c259.jpg",
        "oi_train_cola_valid_1bcc580ad0df7e92.jpg",
        "nh_test_cola_10608059_756337147755744_1283456693_n.jpg",
        "target_product_ddg_0083_jpg.rf.58dd9cbe3c324c4d9913c96f946539e9.jpg",
    }

    kept_records = [r for r in manifest.get("images", []) if r["filename"] not in defective_files]
    removed = []
    for fname in sorted(defective_files):
        img_p = val_img_dir / fname
        lbl_p = val_lbl_dir / f"{Path(fname).stem}.txt"
        if img_p.is_file():
            img_p.unlink()
            removed.append(fname)
        if lbl_p.is_file():
            lbl_p.unlink()

    test_md5s, test_dhashes, test_sources = load_test_leakage_index(TEST_HASHES_PATH)
    train_md5s: set[str] = set()
    train_dhashes: list[int] = []
    train_stems: set[str] = set()
    for p in train_img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hres = hash_image_file(p)
            if hres:
                train_md5s.add(hres[0])
                train_dhashes.append(hres[2])
            train_stems.add(normalize_stem(p.name))

    valid_md5s: set[str] = set()
    valid_dhashes: list[int] = []
    valid_stems: set[str] = set()
    for p in val_img_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            hres = hash_image_file(p)
            if hres:
                valid_md5s.add(hres[0])
                valid_dhashes.append(hres[2])
            valid_stems.add(normalize_stem(p.name))

    oi_dir = ensure_openimages_val_and_test()
    oi_train_csv = oi_dir / "oidv6_train_tincan_beer_juice.csv"
    oi_single_ids: set[str] = set()
    if oi_train_csv.is_file():
        oi_single_map = load_oi_boxes_by_label(
            oi_train_csv, {"/m/02jnhm"}, exclude_group_of=True, exclude_depiction=True
        )
        oi_single_ids = set(oi_single_map.get("/m/02jnhm", {}).keys())

    # 4 visually verified diverse human-GT replacements (2 positive Coca-Cola cans + 2 non-cola HNs)
    rahul_base = EXTERNAL_DIR / "rahul_coke" / "modelTraining"
    replacements: list[tuple[str, Path, Path | None, str, bool]] = [
        (
            "rahul_valid_cola_coca_cola_s_cans",
            rahul_base / "data" / "val" / "images" / "Coca-Cola_s_Cans.jpg",
            rahul_base / "data" / "val" / "labels" / "Coca-Cola_s_Cans.txt",
            "rahul_coke_val",
            True,
        ),
        (
            "rahul_valid_cola_depositphotos_79998788",
            rahul_base / "cokeImg" / "depositphotos_79998788-stock-photo-closeup-of-young-man-holding.jpg",
            rahul_base / "cokeImg" / "depositphotos_79998788-stock-photo-closeup-of-young-man-holding.txt",
            "rahul_coke_human_gt",
            True,
        ),
        (
            "oi_train_hardneg_f3aaa4cce9902cf9",
            oi_dir / "train_tincan_cache" / "f3aaa4cce9902cf9.jpg",
            None,
            "openimages_v7_train_hardneg",
            False,
        ),
        (
            "oi_train_hardneg_3cef7233584d4608",
            oi_dir / "train_tincan_cache" / "3cef7233584d4608.jpg",
            None,
            "openimages_v7_train_hardneg",
            False,
        ),
    ]

    added = []
    for stem, src_img, src_lbl, src_tag, is_pos in replacements:
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing replacement image: {src_img}")
        if src_tag.startswith("openimages_v7_train") and oi_single_ids:
            oi_id = stem.rsplit("_", 1)[-1]
            if oi_id not in oi_single_ids:
                raise AssertionError(f"OI image {oi_id} failed IsGroupOf==0/IsDepiction==0 check")

        if is_pos:
            if src_lbl is None or not src_lbl.is_file():
                raise FileNotFoundError(f"Missing replacement label: {src_lbl}")
            raw_lines = src_lbl.read_text(encoding="utf-8").splitlines()
            yolo_lines, dropped_cls, dropped_tiny = filter_and_remap_yolo_lines(
                raw_lines, keep_classes={0}, min_area=0.0005
            )
            if not yolo_lines or dropped_cls > 0 or dropped_tiny > 0:
                raise AssertionError(
                    f"Invalid positive labels for {stem}: kept={len(yolo_lines)}, dropped_cls={dropped_cls}, dropped_tiny={dropped_tiny}"
                )
            for ln in yolo_lines:
                parts = ln.split()
                assert int(parts[0]) == 0 and (float(parts[3]) * float(parts[4])) >= 0.0005
        else:
            yolo_lines = []

        raw = src_img.read_bytes()
        hres = hash_image_bytes(raw)
        if hres is None:
            raise ValueError(f"Unreadable replacement image: {src_img}")
        md5_h, sha_h, dh, dhf = hres
        norm = normalize_stem(stem)
        if is_test_leaked(md5_h, dh, dhf, test_md5s, test_dhashes, stem, test_sources):
            raise AssertionError(f"Replacement leaked test video: {stem}")
        if norm in train_stems or overlaps_hash_bank(md5_h, dh, dhf, train_md5s, train_dhashes, max_dist=6):
            raise AssertionError(f"Replacement overlapped train/: {stem}")
        if norm in valid_stems or overlaps_hash_bank(md5_h, dh, dhf, valid_md5s, valid_dhashes, max_dist=6):
            raise AssertionError(f"Replacement overlapped valid/: {stem}")

        dst_img = val_img_dir / f"{stem}.jpg"
        dst_lbl = val_lbl_dir / f"{stem}.txt"
        dst_img.write_bytes(raw)
        dst_lbl.write_text(("\n".join(yolo_lines) + "\n") if yolo_lines else "", encoding="utf-8")
        valid_md5s.add(md5_h)
        valid_dhashes.append(dh)
        valid_stems.add(norm)
        kept_records.append(
            {
                "filename": dst_img.name,
                "source": src_tag,
                "category": "positive_cola" if is_pos else "hard_negative",
                "boxes": len(yolo_lines),
                "md5": md5_h,
                "sha256": sha_h,
                "dhash64": int(dh),
                "dhash64_hflip": int(dhf),
            }
        )
        added.append({"filename": dst_img.name, "source": src_tag, "boxes": len(yolo_lines)})

    kept_records.sort(key=lambda r: r["filename"])
    freeze_payload = {
        "frozen": True,
        "nc": 1,
        "names": ["cola"],
        "is_group_of_filtered": True,
        "gt_defects_fixed": True,
        "total_images": len(kept_records),
        "positive_images": sum(1 for r in kept_records if r["boxes"] > 0),
        "hard_negative_images": sum(1 for r in kept_records if r["boxes"] == 0),
        "total_boxes": sum(r["boxes"] for r in kept_records),
        "images": kept_records,
    }
    manifest_path.write_text(json.dumps(freeze_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    verify_valid_frozen(DATA_CLEAN_DIR)
    leakage = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
    return {
        "removed": removed,
        "added": added,
        "gt_defects_fixed": True,
        "total_images": freeze_payload["total_images"],
        "positive_images": freeze_payload["positive_images"],
        "hard_negative_images": freeze_payload["hard_negative_images"],
        "total_boxes": freeze_payload["total_boxes"],
        "leakage_check": leakage,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Curate, freeze valid/, and expand train/ for cola detection.")
    p.add_argument(
        "--mode",
        choices=("curate_freeze", "expand_stage2", "replace_valid_groupof", "fix_valid_gt_defects", "verify"),
        required=True,
        help="Operation mode.",
    )
    p.add_argument("--force-refreeze", action="store_true", help="Allow overwriting existing data/dataset_clean/.")
    p.add_argument("--stage1-weights", type=str, default="weights/stage_1_clean_single_cls.pt")
    p.add_argument("--conf", type=float, default=0.55)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "curate_freeze":
        rep = curate_and_freeze(force_refreeze=args.force_refreeze)
        print(json.dumps({k: v for k, v in rep.items() if k != "audit"}, indent=2))
    elif args.mode == "expand_stage2":
        rep = expand_stage2(Path(args.stage1_weights), conf_thresh=args.conf)
        print(json.dumps(rep, indent=2))
    elif args.mode == "replace_valid_groupof":
        rep = replace_valid_groupof()
        print(json.dumps(rep, indent=2))
    elif args.mode == "fix_valid_gt_defects":
        rep = fix_valid_gt_defects()
        print(json.dumps(rep, indent=2))
    elif args.mode == "verify":
        verify_valid_frozen(DATA_CLEAN_DIR)
        counts = verify_zero_leakage(DATA_CLEAN_DIR, TEST_HASHES_PATH)
        print("Verified frozen valid/ and zero leakage:", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
