# GPUX API 설계 문서

glfw + PyOpenGL + NumPy로 만든 작은 GPU 인터페이스. GL 4.5를 첫 백엔드로 쓰고, 나중에 Vulkan 백엔드로 바꿔 끼울 수 있는 모양으로 API를 잡았다.
이 문서는 **사용자가 알아야 할 것**과 **머릿속 그림(mental model)** 을 적는다. GL 내부를 몰라도 이 문서만으로 쓸 수 있는 것이 목표다.

---

## 1. 목표와 범위

- 시뮬레이션, 실시간 렌더, compute를 Python에서 빠르게 돌린다. 게임 엔진·시뮬레이터의 바닥 계층.
- 사용자는 GL도 VK도 몰라도 된다. GL 상태 기계(무엇이 지금 bind돼 있나)는 사용자에게 보이지 않는다.
- 계산의 중심은 NumPy다. GPU 계산도 쓰지만, 기본 상태의 주인은 NumPy다.
- 같은 씬을 다른 엔진(먼저 로블록스)에서도 "나름대로" 볼 수 있다. 원판 PC에서는 제대로 보인다.

지금 들어 있는 것: GPU 인터페이스 + 얇은 렌더러 + 엔진 중립 씬 데이터 + 로블록스 어댑터.
지금 일부러 뺀 것: ECS, 머티리얼 그래프, 그림자, 텍스처 에셋 파이프라인, RT.

---

## 2. 머릿속 그림

```
            ┌──────────────── 엔진 중립 ────────────────┐
  NumPy ──▶ │ Scene (struct of arrays, Emitter 설명)    │ ──▶ snapshot (JSON)
            └───────────────────────────────────────────┘        │
                       │                                         ├──▶ /scene.json  (아무 엔진)
                       ▼                                         └──▶ /roblox.json (로블록스 변환 완료)
            Renderer (gpux API만 사용, PC 원판 품질)                      │
                       │                                                  ▼
  ┌──────────────── gpux GPU 인터페이스 ─────────────────┐    GpuxSceneClient.server.lua
  │ Window/Input │ Device │ Buffer/Texture/Sampler       │    (Part + ParticleEmitter로 근사)
  │ RenderPipeline/ComputePipeline │ BindGroup │ Pass    │
  └──────────────────────────────────────────────────────┘
                       │
                 GL 4.5 백엔드 (나중에 Vulkan)
```

다섯 가지 개념만 알면 된다.

| 개념 | 한 줄 설명 |
|---|---|
| **Device** | GPU 그 자체. 모든 리소스를 만든다. 창(Window) 하나 또는 헤드리스로 만든다. |
| **Buffer / Texture / Sampler** | GPU 메모리. 만들 때 용도(usage)를 말한다. |
| **Pipeline** | "어떻게 그리나/계산하나"를 생성 시점에 고정한 묶음. 셰이더 + 정점 형식 + 깊이/블렌드/컬링. 만든 뒤엔 안 바뀐다. |
| **BindGroup** | `{바인딩 번호: 리소스}` 딕셔너리. 셰이더가 보는 건 이것뿐이다. 전역 uniform 없음. |
| **Pass** | 일을 담는 범위. `render_pass`(어디에 그리나), `compute_pass`(계산). `with` 블록으로 쓴다. |

루프는 사용자가 가진다.

```python
win = gpux.Window(1280, 720)
dev = gpux.Device(win)
while not win.should_close:
    inp = win.poll()                       # 이 프레임의 입력 스냅샷
    state = step(state, inp.dt)            # NumPy로 상태 갱신
    buf.write(state)                       # 스트리밍 업로드
    with dev.compute_pass() as cp:
        cp.dispatch(update_pipe, group, threads=n)
    with dev.render_pass(win, clear_color=(0, 0, 0, 1)) as rp:
        rp.draw(draw_pipe, group, [vbo], count=36, instances=n)
    win.present()
```

---

## 3. 좌표 규약 (가장 중요)

**gpux 월드 = 오른손 좌표계, +Z 위, +Y 앞, +X 오른쪽, 단위 미터.**

- 모든 엔진 중립 데이터(Scene, snapshot, NumPy 상태)는 이 규약 하나만 쓴다.
- 다른 엔진의 규약으로 바꾸는 건 **경계(어댑터)에서 한 번만** 한다. 변환 코드는 `gpux/conventions.py`에 모여 있고 테스트된다.
- 벡터는 열벡터: `p_world = M @ p_local`. 쿼터니언은 `(x, y, z, w)` 순서의 float32 배열.
- 행렬은 CPU에서 수학 배치 그대로 두고, GPU로 보낼 때만 `math3d.pack_mat4()`로 열 우선(column-major)으로 바꾼다.
- 클립 공간 깊이는 0..1 (Vulkan과 같음). GL에서도 `glClipControl`로 맞춰 두었다. `math3d.perspective(..., depth_zero_to_one=dev.depth_zero_to_one)`.
- 수학은 클래스 없이 함수만 쓴다(`math3d.quat_mul`, `quat_rotate`, `mat4_trs` ...). 전부 배치를 받는다: `(N, 4)` 쿼터니언, `(N, 3)` 점.

로블록스 규약: 오른손, +Y 위, -Z 앞(LookVector), 단위 stud.
변환은 회전 행렬(det = +1)이라 손잡이 방향이 유지된다: `roblox (x, y, z) = (gx, gz, -gy)`.
미터↔stud 비율은 공식 값이 없어서 기본 0.28 m/stud로 두었고 바꿀 수 있다.

---

## 4. 상태의 주인은 누구인가

두 길이 있고, 둘 다 1급이다.

**NumPy가 주인 (기본)**
- 상태는 NumPy 배열에 있다. 매 프레임 `buffer.write(array)`로 GPU에 복사(스트리밍)한다.
- 디버깅이 쉽고, 상태를 네트워크 너머로 복제하기 쉽다(snapshot이 그 예).
- 예: Scene의 엔티티 변환. `scene.position[ids] += ...` 하면 다음 `renderer.update()`에서 올라간다.

**GPU가 주인 (확장)**
- 상태가 GPU 버퍼에만 있고 compute 셰이더가 제자리에서 갱신한다. CPU는 개별 값을 안 본다.
- 수십만 개를 싸게 돌릴 수 있다. 대신 디버깅은 `buffer.read()`로 꺼내 봐야 한다.
- 예: 파티클. 6만 개를 compute로 갱신하고, 그리기 셰이더가 같은 버퍼를 `gl_VertexID`로 직접 읽는다(정점 버퍼 없음).
- 물고기 무리 같은 경우: 평소 자율 이동은 GPU 주인으로, 특정 이벤트는 CPU가 작은 "명령 버퍼"(UBO/SSBO)에 써서 GPU에 알리는 식으로 섞으면 된다.

**메모리 가시성(barrier)은 자동이다.** 셰이더가 GPU 메모리를 쓴 뒤 다음 GPU 접근(그리기, 계산, 읽기, 쓰기) 앞에 gpux가 전체 barrier를 넣는다. 단순하고 항상 맞다. 나중에 세밀한 barrier로 바꿔도 API는 그대로다.

---

## 5. API 둘러보기

### 리소스

```python
vbo   = dev.buffer_from(verts, "vertex")              # NumPy 배열로 바로
ubo   = dev.buffer(256, "uniform")
parts = dev.buffer(n * 32, {"storage", "vertex"})      # 용도는 여러 개 가능
parts.write(array, offset=0)                            # CPU → GPU
back  = parts.read(np.float32)                          # GPU → CPU (GPU를 기다림)

tex   = dev.texture((512, 512), "rgba8", usage=("render", "sampled"))
img   = tex.read(flip=True)                             # 위에서 아래 순서 이미지
smp   = dev.sampler("linear", "clamp")
```

- 용도(usage): 버퍼는 `vertex, index, uniform, storage, indirect, copy`, 텍스처는 `sampled, storage, render, depth`. GL은 무시하지만 Vulkan은 꼭 필요해서 처음부터 받는다. 잘못된 용도로 바인딩하면 바로 에러.
- 텍스처 형식: `rgba8, rgba16f, rgba32f, r32f, r32ui, depth32f`.

### 파이프라인

```python
pipe = dev.render_pipeline(
    vertex=VS, fragment=FS,
    vertex_buffers=[
        gpux.VertexBufferLayout.packed("float32x3", "float32x3"),                         # 정점마다
        gpux.VertexBufferLayout.packed(*["float32x4"] * 6, step="instance", first_location=2),  # 인스턴스마다
    ],
    topology="triangles",            # triangles, triangle_strip, lines, line_strip, points
    depth=gpux.DepthState(test=True, write=True, compare="less"),   # None이면 깊이 없음
    blend=None,                      # None, "alpha", "additive", "premultiplied"
    cull="back",                     # back, front, none (앞면 = 반시계)
)
comp = dev.compute_pipeline(CS)      # comp.local_size, comp.groups_for(threads)
```

그리기마다 파이프라인의 상태 전체를 적용한다. 앞에서 그린 것이 남긴 상태에 영향받지 않는다.

### 바인딩

```python
group = dev.bind_group({
    0: gpux.Uniform(frame_ubo),
    1: gpux.Storage(particles),
    2: gpux.Sampled(albedo, smp),
    3: gpux.StorageImage(out_tex, "write"),
})
```

규칙 두 가지:
1. **바인딩 번호는 종류와 상관없이 고유하게.** UBO 0번과 SSBO 0번을 같이 쓰지 않는다. GL은 허용하지만 Vulkan은 한 번호 공간이라서, 지금부터 지켜 두면 셰이더를 그대로 가져간다.
2. **UBO는 `vec4`와 `mat4`만.** std140 정렬 함정(vec3가 16바이트 차지 등)을 피하는 가장 쉬운 방법. 스칼라 여러 개는 vec4 하나에 묶는다.

### 패스

```python
with dev.compute_pass() as cp:
    cp.dispatch(comp, group, threads=n)          # 또는 groups=(x, y, z)

with dev.render_pass(win) as rp:                  # 화면
    rp.draw(pipe, group, [vbo, inst], count=36, instances=n, index_buffer=ibo)

with dev.render_pass(tex, depth=True, clear_color=(0, 0, 0, 1)) as rp:   # 텍스처에 (헤드리스)
    ...
```

- `depth=True`면 대상 크기의 깊이 버퍼를 자동으로 만들어 재사용한다. 깊이 텍스처를 직접 넘겨도 된다.
- 패스는 중첩할 수 없다.
- GL에서는 패스 안의 명령이 즉시 실행된다. Vulkan 백엔드는 같은 코드를 커맨드 버퍼에 기록했다가 `with` 블록이 끝날 때 제출하게 된다.

### 셰이더

- GLSL에서 `#version` 줄은 쓰지 않는다. gpux가 `#version 450 core`를 붙인다.
- 모든 리소스에 `layout(binding = N)`. 컴파일 에러는 줄 번호가 붙은 소스와 함께 `gpux.ShaderError`로 나온다.
- 공용 선언(프레임 상수 등)은 파일을 이어 붙여서 공유한다(`gpux/render/shaders/frame.glsl` 참고).

### 창과 입력, 헤드리스

```python
inp = win.poll()
inp.key("w"), inp.keys_pressed, inp.mouse, inp.mouse_delta, inp.buttons_down, inp.scroll, inp.dt
dev = gpux.Device.headless(640, 480)   # 보이지 않는 창. 리눅스 서버에서는 xvfb-run으로 실행
```

---

## 6. 엔진 중립 씬

```python
scene = Scene()
crate = scene.add("crate", shape="box", position=(0, 0, 0.5), color=(0.8, 0.5, 0.2))
scene.position[crate] += (0, 0.01, 0)          # 그냥 NumPy 배열
scene.emitters.append(Emitter("fountain", rate=120, gpu_particles=60000, gpu_effect="swirl"))
snap = scene.snapshot()                         # JSON으로 바로 갈 수 있는 dict
```

- 엔티티는 배열 묶음(struct of arrays): `position (N,3)`, `rotation (N,4)`, `scale (N,3)`, `color (N,4)`, `material (N,4)`, `shape`, `alive`. 1만 개 이상도 NumPy로 한 번에 움직인다.
- 모양은 지금 `box, sphere, cylinder, plane` 네 가지. scale 1 = 1 m 상자, 지름 1 m 구, 지름 1 m·높이 1 m(+Z 방향) 원기둥, 1 × 1 m 평면.
- 머티리얼은 엔진 중립 값 세 개: `emissive, metallic, roughness`. 각 엔진이 자기 방식으로 해석한다.
- 씬은 "무엇이 있나"만 말하고 "어떻게 그리나"는 말하지 않는다. 그래서 다른 엔진이 받아 갈 수 있다.

### 파티클: 이식 가능한 설명 + GPU 전용 추가분

`Emitter`의 기본 필드(`rate, lifetime, speed, size, color_start/end, spread_deg, gravity, glow`)는 **어느 엔진이든 이해할 수 있는 설명**이다.
`gpu_particles`(PC에서 유지할 입자 수)와 `gpu_effect`(GLSL 특수 효과 이름, 지금은 `"swirl"`)는 **gpux 렌더러만 쓰는 추가분**이다.

- PC 원판: compute 셰이더가 수만 개 입자를 돌리고, `gpu_effect`가 있으면 그 효과까지 적용한다.
- 로블록스: 추가분은 버리고 기본 필드로 `ParticleEmitter` 하나를 만든다. Rate는 200으로 제한한다. "나름 구현된" 정도가 목표다.

새 GLSL 효과를 넣으려면 `particles.comp`에 분기를 하나 추가하고 `renderer.EFFECTS`에 이름을 등록한다. 다른 엔진 쪽은 손댈 필요가 없다.

---

## 7. 로블록스 호환

흐름: Python 루프가 `SceneServer.publish(scene.snapshot())` → 로블록스 서버 Script가 `/roblox.json`을 주기적으로 받아 Part를 맞춘다.

| gpux | 로블록스 |
|---|---|
| 위치 (m, Z-up) | CFrame 위치 (stud, Y-up) |
| 쿼터니언 | CFrame 회전 행렬 9개 값 |
| box / sphere / cylinder / plane | Block / Ball / Cylinder(+90° 보정, 로블록스 원기둥은 X축 방향) / 얇은 Block |
| emissive > 0 / metallic ≥ 0.5 / 그 외 | Neon / Metal / SmoothPlastic |
| 선형 색 | sRGB Color3 |
| Emitter 기본 필드 | ParticleEmitter (Rate, Lifetime, Speed, Size, Color, Transparency, SpreadAngle, Acceleration, LightEmission) |
| gpu_particles, gpu_effect | 무시 (근사) |
| 조명, 카메라 | 로블록스 자체 것 사용 |

설계 원칙: **변환 계산은 전부 Python에 있다**(`gpux/adapters/roblox.py`, 테스트됨). Lua 스크립트는 숫자를 Part에 복사하고, 폴링 사이를 Heartbeat에서 부드럽게 보간만 한다.

제약:
- 로블록스 HttpService 요청은 로블록스 서버에서 나간다. 공개된 게임이면 Python 쪽이 인터넷에서 닿는 주소여야 한다(예: PC로 가는 터널). Studio 테스트에서 PC 주소로 바로 되는지는 여기서 확인하지 못했다.
- 서버당 분당 요청 수 제한이 있어서 기본 폴링은 0.2초(초당 5회)다.
- Part가 너무 많으면 무거워서 어댑터가 기본 2000개에서 자른다(`parts_truncated` 표시).

---

## 8. Vulkan으로 갈 때

| gpux 개념 | GL 4.5 (지금) | Vulkan (나중) |
|---|---|---|
| Device | GL 컨텍스트 | VkInstance + VkDevice + 큐 |
| Buffer(usage) | glNamedBufferStorage | VkBuffer + 메모리, usage 플래그 그대로 |
| Texture / Sampler | DSA 텍스처 / 샘플러 객체 | VkImage + View / VkSampler |
| RenderPipeline | 프로그램 + VAO(형식만) + 상태 적용 | VkPipeline (동적 렌더링) |
| BindGroup | glBindBufferRange / glBindTextureUnit | 디스크립터 셋 하나 (번호가 이미 고유) |
| Pass | 즉시 실행 | 커맨드 버퍼 기록 후 `with` 끝에서 제출 |
| 자동 barrier | glMemoryBarrier(전체) | 파이프라인 barrier |
| 깊이 0..1 | glClipControl | 기본값 |
| GLSL 450 | 그대로 | glslang/shaderc로 SPIR-V 컴파일 (`set = 0` 추가) |

Vulkan에서 남는 차이: 클립 공간 Y가 아래 방향이라 뷰포트를 뒤집어야 하고, 셰이더를 SPIR-V로 컴파일하는 단계가 생긴다. 둘 다 백엔드 안에서 처리할 수 있다.

---

## 9. 다음 단계 후보

- 그림자(태양 하나, 깊이 텍스처 하나)와 바닥 격자
- 큰 데이터용 스트리밍 개선(영구 매핑 링 버퍼)
- 메시 에셋 불러오기(glTF), 로블록스 쪽은 MeshPart로
- 로블록스 쪽에서 플레이어 입력을 Python으로 돌려보내는 역방향 경로
- 유체 시뮬(PBF)을 이 API 위로 옮기기

---

## 10. 실행과 테스트

```bash
pip install -e .                       # numpy, PyOpenGL, glfw
python examples/01_triangle.py         # 원시 API로 삼각형
python examples/02_scene_viewer.py     # 데모 씬 + http://127.0.0.1:8765/roblox.json
python examples/03_render_to_png.py out/   # 창 없이 PNG로 저장
pip install pytest lupa && pytest      # 테스트 (lupa는 로블록스 스크립트 논리 테스트용)
```

리눅스 서버처럼 화면이 없는 곳에서는 `xvfb-run -a` 를 앞에 붙인다.
