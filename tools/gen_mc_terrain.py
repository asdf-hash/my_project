#!/usr/bin/env python3
"""
gen_mc_terrain.py - generate the GPU data for Minecraft-accurate terrain.

Reads the vanilla Minecraft Java 26.3 worldgen JSON (tools/vanilla_26.3, downloaded from
misode/mcmeta tag 26.3-data if missing) and writes, into src/shaders/ (the Minecraft world type,
mc_terrain.hlsl):

  mc_splines.hlsl       the overworld offset / factor / jaggedness cubic splines as straight-line HLSL,
                        plus the density constants (slides, depth gradient) taken from final_density.json
  mc_noise_layout.hlsl  the seed-independent octave layout (frequencies, weights) of every noise the
                        terrain needs. The per-seed tables are built at runtime by src/mc_seed.cpp, a port
                        of the seeding below.

With --fixture PATH it also writes the tables of --seed (default 0) as C++ arrays, the reference
tests/mc_terrain_tests.cpp checks mc_seed.cpp against (tests/data/mc_tables_seed0.inc).

Usage:   python3 tools/gen_mc_terrain.py [--seed 0 --fixture tests/data/mc_tables_seed0.inc]

The generator ASSERTS the structure of the vanilla data it relies on, so if a future Minecraft version
changes terrain shaping, it fails loudly instead of silently producing different terrain.
"""
import argparse, hashlib, json, math, os, struct, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "vanilla_26.3")
RAW = "https://raw.githubusercontent.com/misode/mcmeta/26.3-data/data/minecraft/worldgen/"

NEEDED = ["noise/continentalness.json", "noise/erosion.json", "noise/ridge.json", "noise/offset.json",
          "noise/jagged.json", "density_function/shift_x.json", "density_function/shift_z.json"] + \
         ["density_function/overworld/%s.json" % n for n in
          ("offset", "factor", "jaggedness", "depth", "sloped_cheese", "final_density", "continents",
           "erosion", "ridges", "ridges_folded")]


def load(rel):
    path = os.path.join(DATA, rel)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", rel)
        urllib.request.urlretrieve(RAW + rel, path)
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------
# Minecraft RNG / noise seeding (verified against cubiomes to 1e-16, see mcref.py)
# ----------------------------------------------------------------------------------------------
M64 = (1 << 64) - 1


def rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M64


def mix13(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


class Xoro:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo & M64, hi & M64
        if self.lo == 0 and self.hi == 0:
            self.lo, self.hi = 0x9E3779B97F4A7C15, 0x6A09E667F3BCC909

    @staticmethod
    def from_seed(seed):
        lo = (seed & M64) ^ 0x6A09E667F3BCC909
        hi = (lo + 0x9E3779B97F4A7C15) & M64
        return Xoro(mix13(lo), mix13(hi))

    def next_long(self):
        l, m = self.lo, self.hi
        n = (rotl((l + m) & M64, 17) + l) & M64
        m ^= l
        self.lo = rotl(l, 49) ^ m ^ ((m << 21) & M64)
        self.hi = rotl(m, 28)
        return n

    def next_int(self, bound):
        l = self.next_long() & 0xFFFFFFFF
        m = l * bound
        n = m & 0xFFFFFFFF
        if n < bound:
            t = ((~bound + 1) & 0xFFFFFFFF) % bound
            while n < t:
                l = self.next_long() & 0xFFFFFFFF
                m = l * bound
                n = m & 0xFFFFFFFF
        return m >> 32

    def next_double(self):
        return (self.next_long() >> 11) * 1.1102230246251565e-16

    def fork(self):
        return Positional(self.next_long(), self.next_long())


class Positional:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def from_hash_of(self, name):
        a, b = struct.unpack(">QQ", hashlib.md5(name.encode()).digest())
        return Xoro(a ^ self.lo, b ^ self.hi)


def improved_noise_tables(rng):
    """ImprovedNoise constructor: (xo, yo, zo, permutation[256])."""
    xo, yo, zo = (rng.next_double() * 256.0 for _ in range(3))
    p = list(range(256))
    for i in range(256):
        j = rng.next_int(256 - i)
        p[i], p[i + j] = p[i + j], p[i]
    return (xo, yo, zo), p


# 26.3 normalised-noise weights (== the pre-26.3 weights for vanilla data, verified to 1e-16)
SIGMA_PERLIN = 0.2702247831245211


def octave_weights(nz):
    count = nz["octave_count"]
    mods = nz.get("amplitude_modifiers") or [1.0] * count
    assert len(mods) == count
    assert nz.get("normalize", True) is True, "only normalize=true noises are supported"
    amp = nz.get("base_amplitude", 1.0) * 2.0 ** (count - 1) / (2.0 ** count - 1.0)
    octs = []
    for i in range(count):
        if mods[i] != 0:
            octs.append((nz["base_octave"] + i, amp * mods[i]))
        amp *= 0.5
    target = sum(abs(a) for _, a in octs)
    var = sum((SIGMA_PERLIN * abs(a)) ** 2 for _, a in octs)
    nf = target / 3.0 / (math.sqrt(var) * math.sqrt(2.0))
    return [(idx, nf * a) for idx, a in octs]


# ----------------------------------------------------------------------------------------------
# float formatting
# ----------------------------------------------------------------------------------------------
def f32(v):
    """Shortest decimal that round-trips through float32, as an HLSL literal."""
    v = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    for prec in range(1, 10):
        s = "%.*g" % (prec, v)
        if struct.unpack("<f", struct.pack("<f", float(s)))[0] == v:
            break
    if "e" in s and 1e-5 <= abs(v) < 1e8:           # prefer plain decimals for readability
        from decimal import Decimal
        s = format(Decimal(s), "f")
    if not any(c in s for c in ".eEn"):
        s += ".0"
    return s + "f"


# ----------------------------------------------------------------------------------------------
# mc_noise_tables.hlsl
# ----------------------------------------------------------------------------------------------
NOISES = [  # (HLSL id name, noise json name)
    ("CONTINENTALNESS", "continentalness"),
    ("EROSION", "erosion"),
    ("RIDGE", "ridge"),
    ("OFFSET", "offset"),
    ("JAGGED", "jagged"),
]


def wrap_lines(items, per_line, indent="  "):
    out = []
    for i in range(0, len(items), per_line):
        out.append(indent + ", ".join(items[i:i + per_line]))
    return ",\n".join(out)


def gen_noise_tables(seed):
    root = Xoro.from_seed(seed).fork()   # RandomState: seed -> forkPositional()
    first_octave_of, count_of = [], []
    freqs, weights, offsets, perms = [], [], [], []
    for _, name in NOISES:
        nz = load("noise/%s.json" % name)
        octs = octave_weights(nz)
        rng = root.from_hash_of("minecraft:" + name)
        fa, fb = rng.fork(), rng.fork()           # NormalNoise: first Perlin, then second Perlin
        first_octave_of.append(len(freqs))
        count_of.append(len(octs))
        for idx, w in octs:
            freqs.append(2.0 ** idx)
            weights.append(w)
            for fac in (fa, fb):                  # sampler 0 = first, sampler 1 = second (x1.0181...)
                off, p = improved_noise_tables(fac.from_hash_of("octave_%d" % idx))
                offsets.extend(off)
                perms.extend(p)
    n = len(freqs)
    words = []
    for t in range(2 * n):
        p = perms[t * 256:(t + 1) * 256]
        for k in range(64):
            words.append("0x%08xu" % (p[4 * k] | p[4 * k + 1] << 8 | p[4 * k + 2] << 16 | p[4 * k + 3] << 24))
    o = []
    o.append("// GENERATED by tools/gen_mc_terrain.py from Minecraft Java 26.3 data - do not edit.")
    o.append("// Seed-independent octave layout of the noises mc_terrain.hlsl samples. Octave records: one per active octave of")
    o.append("// each noise; each has TWO ImprovedNoise samplers (table 2*o = first Perlin, table 2*o+1 = second Perlin sampled at")
    o.append("// x MC_INPUT_FACTOR). The per-seed tables (permutations, offsets) are built at runtime by mc_seed.cpp.")
    o.append("#pragma once")
    o.append("")
    for i, (idname, _) in enumerate(NOISES):
        o.append("static const uint MC_NOISE_%s = %du;" % (idname, i))
    o.append("static const uint MC_OCTAVE_RECORDS = %du;" % n)
    o.append("static const float MC_INPUT_FACTOR = 1.0181268882175227f;")
    o.append("")
    o.append("static const uint MC_NOISE_FIRST_OCTAVE[%d] = { %s };" % (len(NOISES), ", ".join("%du" % v for v in first_octave_of)))
    o.append("static const uint MC_NOISE_OCTAVE_COUNT[%d] = { %s };" % (len(NOISES), ", ".join("%du" % v for v in count_of)))
    o.append("")
    o.append("// octave frequency 2^octaveIndex, and normalisation*amplitude weight")
    o.append("static const float MC_OCTAVE_FREQ[%d] = {\n%s\n};" % (n, wrap_lines([f32(v) for v in freqs], 6)))
    o.append("static const float MC_OCTAVE_WEIGHT[%d] = {\n%s\n};" % (n, wrap_lines([f32(v) for v in weights], 5)))
    o.append("")
    f = []
    f.append("// Seed-%d tables from tools/gen_mc_terrain.py --seed %d; reference for mc_seed.cpp." % (seed, seed))
    f.append("#pragma once")
    f.append("#include <cstdint>")
    f.append("inline constexpr float kMcSeed0Offsets[%d] = {\n%s\n};" % (6 * n, wrap_lines([f32(v) for v in offsets], 6)))
    f.append("inline constexpr std::uint32_t kMcSeed0Perm[%d] = {\n%s\n};" % (len(words), wrap_lines(words, 8)))
    f.append("")
    return "\n".join(o), "\n".join(f)


# ----------------------------------------------------------------------------------------------
# mc_splines.hlsl
# ----------------------------------------------------------------------------------------------
COORD_FIELD = {
    "minecraft:overworld/continents": "s.continents",
    "minecraft:overworld/erosion": "s.erosion",
    "minecraft:overworld/ridges": "s.ridges",
    "minecraft:overworld/ridges_folded": "s.ridgesFolded",
}


class SplineEmitter:
    def __init__(self, prefix):
        self.prefix = prefix
        self.funcs = []   # (name, code), children first
        self.n = 0

    def node(self, sp):
        """Return an HLSL expression for this spline node (literal or function call)."""
        if isinstance(sp, (int, float)):
            return f32(sp)
        coord = COORD_FIELD[sp["coordinate"]]
        pts = sp["points"]
        locs = [p["location"] for p in pts]
        assert locs == sorted(locs) and len(set(locs)) == len(locs), "locations must be strictly increasing"
        vals = [self.node(p["value"]) for p in pts]
        ders = [p["derivative"] for p in pts]
        name = "%s_%d" % (self.prefix, self.n)
        self.n += 1
        L = lambda i: f32(locs[i])
        last = len(pts) - 1
        c = []
        c.append("MC_NOINLINE float %s(McSplineIn s) {" % name)
        c.append("  const float f = %s;" % coord)
        c.append("  if (f < %s) return %s;" % (L(0), self._extend(vals[0], ders[0], L(0))))
        for i in range(last):
            c.append("  if (f < %s) return mcHermite(f, %s, %s, %s, %s, %s, %s);" %
                     (L(i + 1), L(i), L(i + 1), vals[i], vals[i + 1], f32(ders[i]), f32(ders[i + 1])))
        c.append("  return %s;" % self._extend(vals[last], ders[last], L(last)))
        c.append("}")
        self.funcs.append((name, "\n".join(c)))
        return "%s(s)" % name

    @staticmethod
    def _extend(value, deriv, loc):
        # Mth: linearExtend() - derivative 0 returns the value untouched
        if deriv == 0:
            return value
        return "%s + %s * (f - %s)" % (value, f32(deriv), loc)


def unwrap_cache_lerp(df, first, name):
    """cache(lerp(blend_alpha, <first>, X)) -> X     (blend_alpha == 1 and blend_offset == 0 in new terrain)"""
    assert df["type"] == "minecraft:cache", name
    lp = df["input"]
    assert lp["type"] == "minecraft:lerp" and lp["alpha"] == {"type": "minecraft:blend_alpha"}, name
    assert lp["first"] == first, (name, lp["first"])
    return lp["second"]


def gen_splines():
    o = []
    # --- offset: lerp(blend_alpha, blend_offset, add(-0.50375, spline))
    off = unwrap_cache_lerp(load("density_function/overworld/offset.json"), {"type": "minecraft:blend_offset"}, "offset")
    assert off["type"] == "minecraft:add" and off["left"] == -0.50375 and off["right"]["type"] == "minecraft:spline"
    fac = unwrap_cache_lerp(load("density_function/overworld/factor.json"), 10.0, "factor")
    assert fac["type"] == "minecraft:spline"
    jag = unwrap_cache_lerp(load("density_function/overworld/jaggedness.json"), 0.0, "jaggedness")
    assert jag["type"] == "minecraft:spline"

    # --- guard the rest of the terrain definition so a Minecraft change cannot slip through
    depth = load("density_function/overworld/depth.json")
    assert depth == {"type": "minecraft:add",
                     "left": {"type": "minecraft:gradient", "axis": "y", "from_coordinate": -64, "from_value": 1.5,
                              "to_coordinate": 320, "to_value": -1.5},
                     "right": "minecraft:overworld/offset"}, "depth changed"
    sc = load("density_function/overworld/sloped_cheese.json")["input"]
    assert sc["type"] == "minecraft:add" and sc["right"] == "minecraft:overworld/base_3d_noise"
    m = sc["left"]
    assert m["type"] == "minecraft:mul" and m["right"] == 4.0 and m["left"]["type"] == "minecraft:quarter_negative"
    inner = m["left"]["input"]
    assert inner["type"] == "minecraft:mul" and inner["right"] == "minecraft:overworld/factor"
    assert inner["left"]["left"] == "minecraft:overworld/depth"
    jj = inner["left"]["right"]["input"]
    assert jj["left"] == "minecraft:overworld/jaggedness" and jj["right"]["type"] == "minecraft:half_negative"
    jn = jj["right"]["input"]
    assert jn["noise"] == "minecraft:jagged" and jn["xz_scale"] == 1500.0 and jn["y_scale"] == 0.0
    for nm in ("continents", "erosion", "ridges"):
        d = load("density_function/overworld/%s.json" % nm)["input"]
        assert d["xz_scale"] == 0.25 and d["y_scale"] == 0.0 and d["shift_x"] == "minecraft:shift_x" \
            and d["shift_z"] == "minecraft:shift_z", nm
    rf = load("density_function/overworld/ridges_folded.json")      # peaks & valleys, hard-coded in the shader
    assert rf == {"type": "minecraft:mul", "right": -3.0,
                  "left": {"type": "minecraft:add", "right": -0.33333334,
                           "left": {"type": "minecraft:abs", "input": {"type": "minecraft:add", "right": -0.6666667,
                                    "left": {"type": "minecraft:abs", "input": "minecraft:overworld/ridges"}}}}}, "ridges_folded changed"
    assert load("density_function/shift_x.json")["input"] == {"type": "minecraft:shift_a", "noise": "minecraft:offset"}
    assert load("density_function/shift_z.json")["input"] == {"type": "minecraft:shift_b", "noise": "minecraft:offset"}
    fd = load("density_function/overworld/final_density.json")
    interp = fd["left"]["left"]["input"]
    assert interp["type"] == "minecraft:interpolated" and interp["cell_size_xz"] == 4 and interp["cell_size_y"] == 8
    bl = interp["input"]["left"]
    assert bl["type"] == "minecraft:blend_density"
    bot = bl["input"]
    assert bot["type"] == "minecraft:lerp" and bot["alpha"]["from_coordinate"] == -64 and bot["alpha"]["to_coordinate"] == -40 \
        and bot["alpha"]["from_value"] == 0.0 and bot["alpha"]["to_value"] == 1.0
    top = bot["second"]
    assert top["alpha"]["from_coordinate"] == 240 and top["alpha"]["to_coordinate"] == 256 \
        and top["alpha"]["from_value"] == 1.0 and top["alpha"]["to_value"] == 0.0
    assert top["second"]["input"] == "minecraft:overworld/sloped_cheese"
    settings = load("noise_settings/overworld.json")
    assert settings["noise"] == {"height": 384, "min_y": -64}
    sea = settings["sea_level"]

    o.append("// GENERATED by tools/gen_mc_terrain.py from Minecraft Java 26.3 data - do not edit.")
    o.append("#pragma once")
    o.append("")
    o.append("// ---- terrain-shaping constants (final_density / depth / noise_settings of the vanilla overworld) ----")
    o.append("static const float MC_SEA_LEVEL = %s;" % f32(sea))
    o.append("static const float MC_MIN_Y = %s;" % f32(settings["noise"]["min_y"]))
    o.append("static const float MC_DEPTH_Y0 = %s;  static const float MC_DEPTH_V0 = %s;" % (f32(depth["left"]["from_coordinate"]), f32(depth["left"]["from_value"])))
    o.append("static const float MC_DEPTH_Y1 = %s;  static const float MC_DEPTH_V1 = %s;" % (f32(depth["left"]["to_coordinate"]), f32(depth["left"]["to_value"])))
    o.append("static const float MC_OFFSET_BASE = %s;   // added to the offset spline" % f32(off["left"]))
    o.append("static const float MC_SLIDE_BOTTOM_Y0 = %s;  static const float MC_SLIDE_BOTTOM_Y1 = %s;  static const float MC_SLIDE_BOTTOM_DENSITY = %s;" %
             (f32(bot["alpha"]["from_coordinate"]), f32(bot["alpha"]["to_coordinate"]), f32(bot["first"])))
    o.append("static const float MC_SLIDE_TOP_Y0 = %s;  static const float MC_SLIDE_TOP_Y1 = %s;  static const float MC_SLIDE_TOP_DENSITY = %s;" %
             (f32(top["alpha"]["from_coordinate"]), f32(top["alpha"]["to_coordinate"]), f32(top["first"])))
    o.append("static const float MC_JAGGED_XZ_SCALE = %s;" % f32(jn["xz_scale"]))
    o.append("")
    o.append("struct McSplineIn {")
    o.append("  float continents;")
    o.append("  float erosion;")
    o.append("  float ridges;        // raw weirdness")
    o.append("  float ridgesFolded;  // peaks & valleys = -3 * (abs(abs(ridges) - 2/3) - 1/3)")
    o.append("};")
    o.append("")
    o.append("// Mth.lerp + cubic Hermite blend exactly as CubicSpline.Multipoint does for an interior interval")
    o.append("float mcHermite(float f, float loc0, float loc1, float val0, float val1, float der0, float der1) {")
    o.append("  const float dx = loc1 - loc0;")
    o.append("  const float k = (f - loc0) / dx;")
    o.append("  const float r = der0 * dx - (val1 - val0);")
    o.append("  const float t = -der1 * dx + (val1 - val0);")
    o.append("  return (val0 + k * (val1 - val0)) + (k * (1.0f - k)) * (r + k * (t - r));")
    o.append("}")
    o.append("")
    stats = {}
    for fname, tree in (("Offset", off["right"]["spline"]), ("Factor", fac["spline"]), ("Jaggedness", jag["spline"])):
        em = SplineEmitter("mcSpl%s" % fname)
        root_call = em.node(tree)
        for _, code in em.funcs:
            o.append(code)
            o.append("")
        # root is the last emitted function
        root_name = em.funcs[-1][0]
        o.append("MC_NOINLINE float %s(McSplineIn s) { return %s(s); }" % ("mcSpline" + fname, root_name))
        o.append("")
        stats[fname] = em.n
    return "\n".join(o), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="Minecraft world seed (64-bit integer)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "src", "shaders"))
    ap.add_argument("--fixture", help="also write the --seed tables as C++ arrays to this path")
    a = ap.parse_args()
    for rel in NEEDED:
        load(rel)
    layout, fixture = gen_noise_tables(a.seed)
    splines, stats = gen_splines()
    with open(os.path.join(a.out, "mc_noise_layout.hlsl"), "w") as f:
        f.write(layout)
    with open(os.path.join(a.out, "mc_splines.hlsl"), "w") as f:
        f.write(splines)
    if a.fixture:
        with open(a.fixture, "w") as f:
            f.write(fixture)
    print("wrote mc_noise_layout.hlsl and mc_splines.hlsl (%d KB); spline nodes %s%s" %
          (len(splines) // 1024, stats, "; seed %d fixture %s" % (a.seed, a.fixture) if a.fixture else ""))


if __name__ == "__main__":
    main()
