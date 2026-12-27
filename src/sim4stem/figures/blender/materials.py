# © 2026 Ermis Tatsis. All rights reserved.
"""The car's paint and what the data is drawn with. Runs inside Blender; lengths are in centimetres.

What carries data has little shine and gives off part of its own colour, so that a colour in the picture can be
found on its scale: light and shadow then change it by a fifth, not by half.
"""

import bpy

GREEN = (0.0, 0.082, 0.070)         # linear, the greens of the car's own paint, a little lighter for dark ground
FLAKE = 0.022                       # cm


def _new(name):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    return material, tree, out


def _node(tree, kind, inputs=(), **settings):
    node = tree.nodes.new(kind)
    for name, value in settings.items():
        setattr(node, name, value)
    for name, value in dict(inputs).items():
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, node.inputs[name])
        else:
            node.inputs[name].default_value = value
    return node


def _plain(name, colour, metallic, roughness, coat=0.0, specular=0.5):
    material, tree, out = _new(name)
    shader = _node(tree, "ShaderNodeBsdfPrincipled", {"Base Color": (*colour, 1), "Metallic": metallic, "Roughness": roughness,
                                                      "Coat Weight": coat, "Coat Roughness": 0.03, "Specular IOR Level": specular})
    tree.links.new(shader.outputs[0], out.inputs[0])
    return material


def green():
    """Metal flakes, each tilted a little its own way, under clear lacquer."""
    material, tree, out = _new("green")
    place = _node(tree, "ShaderNodeTexCoord")
    flakes = _node(tree, "ShaderNodeTexVoronoi", {"Vector": place.outputs["Object"], "Scale": 1 / FLAKE})
    tilt = _node(tree, "ShaderNodeVectorMath", {0: flakes.outputs["Color"], 1: (0.5, 0.5, 0.5)}, operation="SUBTRACT")
    normal = _node(tree, "ShaderNodeNewGeometry")
    bent = _node(tree, "ShaderNodeVectorMath", {0: tilt.outputs[0], 1: (0.16, 0.16, 0.16), 2: normal.outputs["Normal"]}, operation="MULTIPLY_ADD")
    unit = _node(tree, "ShaderNodeVectorMath", {0: bent.outputs[0]}, operation="NORMALIZE")
    shader = _node(tree, "ShaderNodeBsdfPrincipled", {"Base Color": (*GREEN, 1), "Metallic": 1.0, "Roughness": 0.32, "Normal": unit.outputs[0],
                                                      "Coat Weight": 1.0, "Coat Roughness": 0.02, "Coat IOR": 1.5})
    tree.links.new(shader.outputs[0], out.inputs[0])
    return material


PAINTS = {
    "green": green,
    "black": lambda: _plain("black", (0.006, 0.006, 0.007), 0.0, 0.14, coat=1.0),
    "tyre": lambda: _plain("tyre", (0.010, 0.010, 0.011), 0.0, 0.34),
    "helmet": lambda: _plain("helmet", (0.004, 0.004, 0.004), 0.0, 0.06, coat=1.0),
    "steel": lambda: _plain("steel", (0.62, 0.62, 0.63), 1.0, 0.16),
    "clay": lambda: _plain("clay", (0.16, 0.165, 0.175), 0.0, 0.42),
    "shadow": lambda: _plain("shadow", (0.030, 0.031, 0.034), 0.0, 0.45),
}


def floor(centre, near, far, colour=0.015, roughness=0.32):
    """Dark satin that fades into the backdrop between the distances `near` and `far`, so that there is no horizon."""
    material, tree, out = _new("floor")
    place = _node(tree, "ShaderNodeNewGeometry").outputs["Position"]
    away = _node(tree, "ShaderNodeVectorMath", {0: place, 1: centre}, operation="DISTANCE")
    fade = _node(tree, "ShaderNodeMapRange", {"Value": away.outputs["Value"], "From Min": near, "From Max": far, "To Min": 1.0, "To Max": 0.0},
                 interpolation_type="SMOOTHERSTEP")
    shader = _node(tree, "ShaderNodeBsdfPrincipled", {"Base Color": (colour, colour, 1.06 * colour, 1), "Roughness": roughness, "Specular IOR Level": 0.22,
                                                      "Alpha": fade.outputs[0]})
    tree.links.new(shader.outputs[0], out.inputs[0])
    return material


def sky(steps, backdrop):
    """A world that the paint mirrors as a soft dome and the camera sees as one dark colour."""
    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    ray = _node(tree, "ShaderNodeTexCoord").outputs["Generated"]
    height = _node(tree, "ShaderNodeSeparateXYZ", {0: ray}).outputs["Z"]
    share = _node(tree, "ShaderNodeMapRange", {"Value": height, "From Min": -1.0, "From Max": 1.0})
    ramp = _node(tree, "ShaderNodeValToRGB", {0: share.outputs[0]})
    for k, (place, light) in enumerate(steps):
        point = ramp.color_ramp.elements[k] if k < 2 else ramp.color_ramp.elements.new(place)
        point.position, point.color = place, (light, light, light, 1)
    seen = _node(tree, "ShaderNodeLightPath").outputs["Is Camera Ray"]
    mix = _node(tree, "ShaderNodeMix", {"Factor": seen, "A": ramp.outputs[0], "B": (*backdrop, 1)}, data_type="RGBA")
    glow = _node(tree, "ShaderNodeBackground", {"Color": mix.outputs["Result"]})
    tree.links.new(glow.outputs[0], _node(tree, "ShaderNodeOutputWorld").inputs[0])
    return world


def _coloured(tree, name="colour"):
    return _node(tree, "ShaderNodeAttribute", attribute_name=name).outputs["Color"]


def matte(own=0.35, roughness=0.42):
    """A solid that carries its colour in the attribute `colour`."""
    material, tree, out = _new("matte")
    colour = _coloured(tree)
    shader = _node(tree, "ShaderNodeBsdfPrincipled", {"Base Color": colour, "Roughness": roughness, "Specular IOR Level": 0.28,
                                                      "Emission Color": colour, "Emission Strength": own})
    tree.links.new(shader.outputs[0], out.inputs[0])
    return material


def veil(middle=0.35, edge=0.9, own=0.3, roughness=0.25):
    """A thin coloured skin: seen through where it faces the eye, and closed along its outline."""
    material, tree, out = _new("veil")
    colour = _coloured(tree)
    rim = _node(tree, "ShaderNodeLayerWeight", {"Blend": 0.42})
    cover = _node(tree, "ShaderNodeMapRange", {"Value": rim.outputs["Facing"], "To Min": middle, "To Max": edge})
    shader = _node(tree, "ShaderNodeBsdfPrincipled", {"Base Color": colour, "Roughness": roughness, "Specular IOR Level": 0.35, "Emission Color": colour,
                                                      "Emission Strength": own, "Alpha": cover.outputs[0]})
    tree.links.new(shader.outputs[0], out.inputs[0])
    return material


def sheet(own=0.75):
    """A cut through the air: flat colour, with its opacity in the attribute `cover`."""
    material, tree, out = _new("sheet")
    cover = _node(tree, "ShaderNodeAttribute", attribute_name="cover")
    glow = _node(tree, "ShaderNodeEmission", {"Color": _coloured(tree), "Strength": own})
    clear = _node(tree, "ShaderNodeBsdfTransparent")
    mix = _node(tree, "ShaderNodeMixShader", {0: cover.outputs["Fac"], 1: clear.outputs[0], 2: glow.outputs[0]})
    tree.links.new(mix.outputs[0], out.inputs[0])
    return material


def cloud(stops, thick, own=1.0):
    """A volume that takes away light in proportion to the grid `density` (0 to 1) and gives off the colour of its scale.

    `stops` are (place, (r, g, b)) along the scale; `thick` is the extinction per cm where the density is 1.
    """
    material, tree, out = _new("cloud")
    value = _node(tree, "ShaderNodeAttribute", attribute_name="density").outputs["Fac"]
    ramp = _node(tree, "ShaderNodeValToRGB", {0: value})
    points = ramp.color_ramp.elements
    while len(points) > 1:
        points.remove(points[-1])
    for k, (place, colour) in enumerate(stops):
        point = points[0] if k == 0 else points.new(place)
        point.position, point.color = place, (*colour, 1)
    amount = _node(tree, "ShaderNodeMath", {0: value, 1: thick}, operation="MULTIPLY")
    glow = _node(tree, "ShaderNodeMath", {0: amount.outputs[0], 1: own}, operation="MULTIPLY")
    dark = _node(tree, "ShaderNodeVolumeAbsorption", {"Color": (0, 0, 0, 1), "Density": amount.outputs[0]})
    light = _node(tree, "ShaderNodeEmission", {"Color": ramp.outputs[0], "Strength": glow.outputs[0]})
    both = _node(tree, "ShaderNodeAddShader", {0: dark.outputs[0], 1: light.outputs[0]})
    tree.links.new(both.outputs[0], out.inputs["Volume"])
    return material


def bare(name="colour"):
    """Nothing but the attribute, unlit: for reading numbers back out of a picture."""
    material, tree, out = _new("bare")
    glow = _node(tree, "ShaderNodeEmission", {"Color": _coloured(tree, name), "Strength": 1.0})
    tree.links.new(glow.outputs[0], out.inputs[0])
    return material
