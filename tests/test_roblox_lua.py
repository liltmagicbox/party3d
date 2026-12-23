"""Run the Roblox script against a tiny fake of the Roblox API.

This cannot prove the script works inside Roblox, but it checks the script's
own logic with real data from the Python adapter: it parses, creates one Part
per entity with the right shape/size/CFrame, creates the emitters, removes
what disappears, and glides parts on Heartbeat. Needs ``pip install lupa``.
"""

import json
from pathlib import Path

import pytest

from gpux.adapters import roblox
from gpux.scene import Emitter, Scene

lupa = pytest.importorskip("lupa")

SCRIPT = Path(__file__).parents[1] / "roblox" / "GpuxSceneClient.server.lua"

FAKE_ROBLOX = r"""
local made = {}
local function vec3(x, y, z) return {kind = "Vector3", x = x, y = y, z = z} end
Vector3 = {new = vec3}
Vector2 = {new = function(x, y) return {kind = "Vector2", x = x, y = y} end}
Color3 = {new = function(r, g, b) return {kind = "Color3", r = r, g = g, b = b} end}
NumberRange = {new = function(a, b) return {kind = "NumberRange", min = a, max = b} end}
NumberSequence = {new = function(a, b) return {kind = "NumberSequence", a = a, b = b} end}
ColorSequence = {new = function(a, b) return {kind = "ColorSequence", a = a, b = b} end}

local cfmeta = {}
cfmeta.__index = cfmeta
function cfmeta:Lerp(other, alpha)
    local n = {}
    for i = 1, 12 do n[i] = self.v[i] + (other.v[i] - self.v[i]) * alpha end
    return setmetatable({v = n}, cfmeta)
end
CFrame = {new = function(...) return setmetatable({v = {...}}, cfmeta) end}

local function enumTable(prefix)
    return setmetatable({}, {__index = function(_, k) return {Name = k, enum = prefix} end})
end
Enum = {PartType = enumTable("PartType"), Material = enumTable("Material"),
        SurfaceType = enumTable("SurfaceType"), NormalId = enumTable("NormalId")}

local instmeta = {}
instmeta.__index = function(t, k)
    if k == "Destroy" then return function(self) self.destroyed = true; self.Parent = nil end end
    if k == "FindFirstChild" then return function(self, name) return nil end end
    return rawget(t, "_props")[k]
end
instmeta.__newindex = function(t, k, v) rawget(t, "_props")[k] = v end
Instance = {new = function(class)
    local obj = setmetatable({_props = {ClassName = class}}, instmeta)
    table.insert(made, obj)
    return obj
end}
workspace = Instance.new("Workspace")

local heartbeat = nil
local poller = nil
local http_body = "{}"
local services = {
    HttpService = {
        GetAsync = function(self, url, nocache) return http_body end,
        JSONDecode = function(self, s) return decode_json(s) end,
    },
    RunService = {Heartbeat = {Connect = function(self, fn) heartbeat = fn end}},
}
game = {GetService = function(self, name) return services[name] end}
task = {
    spawn = function(fn) poller = coroutine.create(fn); coroutine.resume(poller) end,
    wait = function(s) coroutine.yield() end,
}
warn = function(...) end

return {
    made = made,
    set_body = function(b) http_body = b end,
    poll = function() assert(coroutine.resume(poller)) end,
    beat = function(dt) heartbeat(dt) end,
}
"""


def _to_lua(lua, value):
    if isinstance(value, dict):
        return lua.table_from({k: _to_lua(lua, v) for k, v in value.items()})
    if isinstance(value, list):
        return lua.table_from([_to_lua(lua, v) for v in value])
    return value


def _scene(with_lamp=True):
    s = Scene()
    s.add("ground", "plane", scale=(10, 10, 1))
    s.add("pillar", "cylinder", position=(0, 0, 1), scale=(0.5, 0.5, 2))
    if with_lamp:
        s.add("lamp", "sphere", position=(0, 0, 3), emissive=2.0)
    s.emitters.append(Emitter("fountain", gpu_particles=50000, gpu_effect="swirl"))
    return s


def test_script_builds_and_updates_parts():
    lua = lupa.LuaRuntime(unpack_returned_tuples=True)
    lua.globals().decode_json = lambda s: _to_lua(lua, json.loads(s))
    fake = lua.execute(FAKE_ROBLOX)
    first = roblox.to_roblox(_scene().snapshot(), 1.0)
    fake.set_body(json.dumps(first))
    lua.execute(SCRIPT.read_text())  # runs the script; its poller does the first GET

    made = list(fake.made.values())
    parts = {p.Name: p for p in made if p.ClassName == "Part" and not p.destroyed}
    assert {"ground", "pillar", "lamp", "Emitter_fountain"} <= set(parts)
    pillar = parts["pillar"]
    assert pillar.Shape.Name == "Cylinder"
    assert (pillar.Size.x, pillar.Size.y, pillar.Size.z) == (2.0, 0.5, 0.5)
    assert parts["lamp"].Material.Name == "Neon"
    emitter = [p for p in made if p.ClassName == "ParticleEmitter"][0]
    assert emitter.Rate == first["emitters"][0]["rate"]

    # Next snapshot: the lamp is gone and the pillar moved up 1 m.
    s = _scene(with_lamp=False)
    s.position[s.find("pillar")] += (0, 0, 1)
    s.frame = 1
    fake.set_body(json.dumps(roblox.to_roblox(s.snapshot(), 1.0)))
    fake.poll()
    assert parts["lamp"].destroyed
    y_before = pillar.CFrame.v[2]
    for _ in range(120):
        fake.beat(1 / 60)
    assert pillar.CFrame.v[2] == pytest.approx(y_before + 1.0, abs=1e-3)
