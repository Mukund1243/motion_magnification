"""Build manifest.tsv: dest_relpath, url, size_bytes, checksum ("md5:..", "sha256:.." or "")

Sizes come from the Zenodo/Mendeley APIs or an HTTP HEAD (MIT servers).
Run: python3 make_manifest.py > manifest.tsv
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

GS_BELOW = "real/global_shutter/below_nyquist"
RS_ABOVE = "real/rolling_shutter/above_nyquist"
RS_BELOW = "real/rolling_shutter/below_nyquist"   # consumer CMOS cameras
UA = {"User-Agent": "dataset-fetch/1.0"}

ZENODO = {  # record id -> dest folder
    "21476609": f"{GS_BELOW}/printer_bed",
    "10412857": f"{RS_BELOW}/camelot",
    "7988227": f"{RS_BELOW}/tree_sway/pines_manitou",
    "7988211": f"{RS_BELOW}/tree_sway/oak_trout_lake",
    "14977623": f"{RS_BELOW}/tree_sway/fir_niwot",
    "18021913": f"{GS_BELOW}/dmd_structures",
}
MENDELEY = {"t8chgd4dy6": f"{GS_BELOW}/lado_roige_shaker"}  # fps checked after download

VM = "https://data.csail.mit.edu/vidmag/VisualMic/"
VV = "http://data.csail.mit.edu/vidmag/VisualVibrometry/rods/"
# 22-inch rods with material properties in rod_properties.xlsx (wood ID1 / fiberglass ID7 have none);
# ids from the visualvibrometry.com table: Aluminum 5, Steel 3, Copper 9, Brass 11, Wood 1, Fiberglass 7
RODS = {
    "steel": "22inch_cines/RodID3-L2200Sramp06-Nov-2014-21-08.cine",
    "aluminum": "22inch_cines/RodID5-L2200Sramp06-Nov-2014-20-13.cine",
    "copper": "22inch_cines/RodID9-L2200Sramp06-Nov-2014-22-51.cine",
    "brass": "22inch_cines/RodID11-L2200Sramp06-Nov-2014-22-20.cine",
}
EVM = ["baby", "baby2", "face", "face2", "guitar", "subway", "shadow", "camera", "wrist"]
DEMO_ZIPS = {
    "demo_no_gt/phase_based": "https://people.csail.mit.edu/nwadhwa/phase-video/video/Source%20and%20Result%20Videos.zip",
    "demo_no_gt/riesz": "https://people.csail.mit.edu/nwadhwa/riesz-pyramid/RieszPyrData.zip",
    "demo_no_gt/accel_mag": "https://acceleration-magnification.github.io/videos.zip",
}


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def head_size(url):
    """Content-Length in bytes, or None if the server says 404."""
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            size = r.headers.get("Content-Length")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    if size is None:
        raise RuntimeError(f"no Content-Length for {url}")
    return int(size)


def rows():
    for rec, dest in ZENODO.items():
        for f in get_json(f"https://zenodo.org/api/records/{rec}")["files"]:
            yield f"{dest}/{f['key']}", f["links"]["self"], f["size"], f["checksum"]
    for ds, dest in MENDELEY.items():
        files = get_json(f"https://data.mendeley.com/public-api/datasets/{ds}/files?folder_id=root&version=1")
        for f in files:
            c = f["content_details"]
            yield f"{dest}/{f['filename']}", c["download_url"], c["size"], f"sha256:{c['sha256_hash']}"
    vm_files = [line.strip() for line in open(sys.argv[1]) if line.strip()]
    for rel in vm_files:
        dest = f"{RS_ABOVE}/visualmic_kitkat" if rel.startswith("RollingShutter/") else f"{GS_BELOW}/visualmic"
        name = rel.replace("/", "__") if rel.startswith("Chips2-2200Hz/") else rel.split("/")[-1]
        url = VM + urllib.parse.quote(rel)
        yield f"{dest}/{name}", url, head_size(url), ""
    yield f"{GS_BELOW}/vibrometry_rods/rod_properties.xlsx", VV + "rod_properties.xlsx", head_size(VV + "rod_properties.xlsx"), ""
    for material, rel in RODS.items():
        url = VV + rel
        yield f"{GS_BELOW}/vibrometry_rods/{material}_22in_{rel.split('/')[-1]}", url, head_size(url), ""
    for name in EVM:
        url = f"https://people.csail.mit.edu/mrub/evm/video/{name}.mp4"
        yield f"demo_no_gt/evm/{name}.mp4", url, head_size(url), ""
    for dest, url in DEMO_ZIPS.items():
        yield f"{dest}/{urllib.parse.unquote(url.split('/')[-1])}", url, head_size(url), ""


if __name__ == "__main__":
    for dest, url, size, checksum in rows():
        if size is None:
            print(f"MISSING (skipped): {url}", file=sys.stderr)
            continue
        print(f"{dest}\t{url}\t{size}\t{checksum}")
