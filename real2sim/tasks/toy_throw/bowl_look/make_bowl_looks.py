"""Write look variants of the blue slanted bowl: the same USD (geometry, colliders, mass, physics material) with only the
visual material replaced, so a variant can be swapped in with collect_throw_yb.py --bowl_usd without changing physics.

The real bowl (photos data_local/scratch_claude/sol62/object_photos/img/IMG_3382-3386.jpg) is clear, glossy, cyan-dyed
plastic: the table shows through it, red is cut strongly (0.15-0.85 of the bare mat through two walls) while green and
blue come out brighter than the mat (the dyed plastic scatters light), and the rolled rim and foot ring look more
saturated. A pure transmission filter cannot brighten anything, so the variants use OmniSurface with a thin-walled
specular transmission (the see-through tint) plus a small cyan diffuse part (the glow) and a glossy coat-free reflection;
the rim and foot ring get a denser version. They need the renderer's translucency on (collect_throw_yb.py --translucency).

    python3 real2sim/tasks/toy_throw/bowl_look/make_bowl_looks.py [name ...]   # -> data_local/throw_objects/looks/blue_bowl_<name>.usda
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / "data_local/throw_objects/blue_bowl.usda"
OUT = REPO / "data_local/throw_objects/looks"
EDGE_MESHES = ("rim", "foot_ring")       # thicker plastic: the denser material

# name -> (wall, edge): transmission weight / colour, diffuse weight / colour, reflection roughness
VARIANTS = {
    "glass_a": (dict(tw=0.90, tc=(0.45, 0.88, 1.00), dw=0.10, dc=(0.00, 0.45, 0.62), rough=0.03),
                dict(tw=0.70, tc=(0.25, 0.75, 0.95), dw=0.30, dc=(0.00, 0.40, 0.60), rough=0.03)),
    "glass_b": (dict(tw=0.80, tc=(0.40, 0.85, 1.00), dw=0.20, dc=(0.00, 0.50, 0.68), rough=0.03),
                dict(tw=0.55, tc=(0.20, 0.70, 0.95), dw=0.45, dc=(0.00, 0.45, 0.65), rough=0.03)),
    "glass_c": (dict(tw=0.95, tc=(0.60, 0.92, 1.00), dw=0.05, dc=(0.00, 0.45, 0.62), rough=0.03),
                dict(tw=0.80, tc=(0.35, 0.80, 0.97), dw=0.20, dc=(0.00, 0.40, 0.60), rough=0.03)),
    # 2026-12-01, after the first renders (glass_a: solid teal, no table showing through): a thin-walled sheet tints at
    # each of the 4 surfaces between the camera and the table (2 walls x outer + inner), so the per-surface tint must be
    # near white; measured two-wall red ratio 0.3-0.85 -> ~0.75-0.95 per surface.
    "glass_d": (dict(tw=0.96, tc=(0.85, 0.97, 1.00), dw=0.04, dc=(0.00, 0.50, 0.65), rough=0.02),
                dict(tw=0.85, tc=(0.60, 0.90, 1.00), dw=0.15, dc=(0.00, 0.45, 0.62), rough=0.02)),
    "glass_e": (dict(tw=0.93, tc=(0.75, 0.95, 1.00), dw=0.07, dc=(0.00, 0.55, 0.70), rough=0.02),
                dict(tw=0.80, tc=(0.50, 0.88, 1.00), dw=0.20, dc=(0.00, 0.50, 0.68), rough=0.02)),
    # solid plastic (not thin-walled): the tint comes from absorption along the path in the 2 mm shell, so grazing views
    # and the thicker rim / foot ring come out more saturated on their own, as on the real bowl
    "vol_a": (dict(tw=0.97, tc=(0.55, 0.90, 1.00), dw=0.03, dc=(0.00, 0.50, 0.65), rough=0.02, thin=False, depth=0.002),
              dict(tw=0.97, tc=(0.55, 0.90, 1.00), dw=0.03, dc=(0.00, 0.50, 0.65), rough=0.02, thin=False, depth=0.002)),
}


# variants whose visual meshes do not cast shadows: <base>_ns = <base> without the shadow
NO_SHADOW = {"glass_d_ns": "glass_d", "glass_e_ns": "glass_e", "vol_a_ns": "vol_a"}
VARIANTS.update({k: VARIANTS[v] for k, v in NO_SHADOW.items()})


def material(name, p):
    sh = f"/BlueBowl/Looks/{name}/Shader"
    c3 = lambda c: f"({c[0]}, {c[1]}, {c[2]})"
    return f'''        def Material "{name}"
        {{
            token outputs:mdl:surface.connect = <{sh}.outputs:out>
            token outputs:mdl:displacement.connect = <{sh}.outputs:out>
            token outputs:mdl:volume.connect = <{sh}.outputs:out>

            def Shader "Shader"
            {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniSurface.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniSurface"
                float inputs:diffuse_reflection_weight = {p['dw']}
                color3f inputs:diffuse_reflection_color = {c3(p['dc'])}
                float inputs:specular_reflection_weight = 1
                float inputs:specular_reflection_roughness = {p['rough']}
                float inputs:specular_reflection_ior = 1.49
                bool inputs:enable_specular_transmission = 1
                float inputs:specular_transmission_weight = {p['tw']}
                color3f inputs:specular_transmission_color = {c3(p['tc'])}
                float inputs:specular_transmission_scattering_depth = {p.get('depth', 0.0)}
                bool inputs:thin_walled = {1 if p.get('thin', True) else 0}
                token outputs:out
            }}
        }}
'''


def main():
    src = SRC.read_text()
    m = re.search(r'\n    def Scope "Looks"\n    \{\n.*?\n    \}\n', src, flags=re.S)
    assert m, "no Looks scope"
    assert src.count("rel material:binding = </BlueBowl/Looks/Plastic>") == 6
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(VARIANTS)     # only these variants (a render may be reading the others)
    for name in names:
        wall, edge = VARIANTS[name]
        looks = '\n    def Scope "Looks"\n    {\n' + material("Plastic", wall) + "\n" + material("PlasticEdge", edge) + "    }\n"
        out = src[:m.start()] + looks + src[m.end():]
        for mesh in EDGE_MESHES:                 # rebind the rim and the foot ring to the denser material
            pat = re.compile(r'(def Mesh "%s" \(.*?rel material:binding = </BlueBowl/Looks/)Plastic>' % mesh, re.S)
            out, k = pat.subn(r"\1PlasticEdge>", out, count=1)
            assert k == 1, mesh
        if name in NO_SHADOW:                    # the RTX real-time renderer gives a translucent mesh a fully opaque shadow;
            vis = out.index('def Xform "visuals"')   # the real bowl lets most light through, so its visual meshes cast none
            col = out.index('def Xform "collision"')
            part, k = re.subn(r'(\n( +)uniform bool doubleSided = 1\n)', r'\1\2bool primvars:doNotCastShadows = 1\n',
                              out[vis:col])
            assert k == 6, k
            out = out[:vis] + part + out[col:]
        path = OUT / f"blue_bowl_{name}.usda"
        path.write_text(out)
        print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
