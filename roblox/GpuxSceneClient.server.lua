--[[
GpuxSceneClient: shows a gpux scene inside Roblox, in Roblox's own way.

Put this Script in ServerScriptService. It polls the Python SceneServer
(gpux.scene.SceneServer, endpoint /roblox.json) and keeps Parts and
ParticleEmitters in sync with it. All coordinate and unit conversion is
already done in Python (gpux/adapters/roblox.py); this script only copies
numbers onto instances.

Setup
  1. Game Settings > Security > "Allow HTTP Requests" = On.
  2. Set URL below to where the Python side is reachable.
     Roblox game servers make the request, so a published game needs a public
     address (for example a tunnel to your PC). For Studio play-testing, try
     your PC's address first.

What is approximated on purpose
  - gpux GPU particles (tens of thousands, GLSL effects such as "swirl")
    become one ordinary ParticleEmitter with a capped Rate.
  - Spheres are round Balls; materials map to Neon / Metal / SmoothPlastic.
  - Lighting and camera stay Roblox's own.
--]]

local HttpService = game:GetService("HttpService")
local RunService = game:GetService("RunService")

local URL = "http://127.0.0.1:8765/roblox.json"
local POLL_SECONDS = 0.2 -- 5 requests per second; Roblox allows about 500 per minute per server
local SMOOTHING = 12 -- higher follows the source more tightly

local folder = workspace:FindFirstChild("GpuxScene")
if folder == nil then
	folder = Instance.new("Folder")
	folder.Name = "GpuxScene"
	folder.Parent = workspace
end

local parts = {} -- entity id -> Part
local targets = {} -- entity id -> CFrame to move towards
local emitters = {} -- emitter name -> { holder = Part, emitter = ParticleEmitter }
local lastFrame = -1

local function toCFrame(t)
	return CFrame.new(t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12])
end

local function toColor(t)
	return Color3.new(t[1], t[2], t[3])
end

local function applyPart(p)
	local part = parts[p.id]
	if part ~= nil and part.Shape.Name ~= p.shape then
		part:Destroy()
		part = nil
	end
	if part == nil then
		part = Instance.new("Part")
		part.Anchored = true
		part.TopSurface = Enum.SurfaceType.Smooth
		part.BottomSurface = Enum.SurfaceType.Smooth
		part.Shape = Enum.PartType[p.shape]
		part.CFrame = toCFrame(p.cframe)
		part.Parent = folder
		parts[p.id] = part
	end
	part.Name = p.name
	part.Size = Vector3.new(p.size[1], p.size[2], p.size[3])
	part.Color = toColor(p.color)
	part.Transparency = p.transparency
	part.Material = Enum.Material[p.material]
	targets[p.id] = toCFrame(p.cframe)
end

local function applyEmitter(e)
	local entry = emitters[e.name]
	if entry == nil then
		local holder = Instance.new("Part")
		holder.Name = "Emitter_" .. e.name
		holder.Anchored = true
		holder.CanCollide = false
		holder.CanQuery = false
		holder.CanTouch = false
		holder.Transparency = 1
		holder.Size = Vector3.new(0.2, 0.2, 0.2)
		holder.Parent = folder
		local pe = Instance.new("ParticleEmitter")
		pe.EmissionDirection = Enum.NormalId.Top -- the holder's +Y points along the emitter direction
		pe.Parent = holder
		entry = { holder = holder, emitter = pe }
		emitters[e.name] = entry
	end
	entry.holder.CFrame = toCFrame(e.cframe)
	local pe = entry.emitter
	pe.Rate = e.rate
	pe.Lifetime = NumberRange.new(e.lifetime[1], e.lifetime[2])
	pe.Speed = NumberRange.new(e.speed[1], e.speed[2])
	pe.Size = NumberSequence.new(e.size[1], e.size[2])
	pe.Color = ColorSequence.new(toColor(e.color[1]), toColor(e.color[2]))
	pe.Transparency = NumberSequence.new(e.transparency[1], e.transparency[2])
	pe.SpreadAngle = Vector2.new(e.spread_deg, e.spread_deg)
	pe.Acceleration = Vector3.new(e.acceleration[1], e.acceleration[2], e.acceleration[3])
	pe.LightEmission = e.light_emission
end

local function applySnapshot(data)
	if data.format ~= "gpux.roblox" or data.frame == lastFrame then
		return
	end
	lastFrame = data.frame

	local seenParts = {}
	for _, p in ipairs(data.parts) do
		applyPart(p)
		seenParts[p.id] = true
	end
	for id, part in pairs(parts) do
		if not seenParts[id] then
			part:Destroy()
			parts[id] = nil
			targets[id] = nil
		end
	end

	local seenEmitters = {}
	for _, e in ipairs(data.emitters) do
		applyEmitter(e)
		seenEmitters[e.name] = true
	end
	for name, entry in pairs(emitters) do
		if not seenEmitters[name] then
			entry.holder:Destroy()
			emitters[name] = nil
		end
	end
end

-- Network: poll in the background, never block the frame.
task.spawn(function()
	local warned = false
	while true do
		local ok, body = pcall(HttpService.GetAsync, HttpService, URL, true)
		if ok then
			local decoded, data = pcall(HttpService.JSONDecode, HttpService, body)
			if decoded then
				applySnapshot(data)
				warned = false
			end
		elseif not warned then
			warn("GpuxSceneClient: cannot reach " .. URL .. " (" .. tostring(body) .. ")")
			warned = true
		end
		task.wait(POLL_SECONDS)
	end
end)

-- Motion: glide towards the latest positions between polls.
RunService.Heartbeat:Connect(function(dt)
	local alpha = 1 - math.exp(-SMOOTHING * dt)
	for id, part in pairs(parts) do
		local target = targets[id]
		if target ~= nil then
			part.CFrame = part.CFrame:Lerp(target, alpha)
		end
	end
end)
