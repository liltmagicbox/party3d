# gpux

glfw + PyOpenGL + NumPy로 만든 작은 GPU 인터페이스. GL 4.5 우선, Vulkan으로 바꿔 끼울 수 있게 설계했다.
같은 씬을 PC에서는 원판 품질(GLSL compute 파티클 포함)로, 로블록스에서는 Part와 기본 ParticleEmitter로 "나름대로" 보여준다.

설계와 사용법은 [GPUX_API_DESIGN.md](GPUX_API_DESIGN.md)에 있다.

## 빠른 시작

```bash
pip install -e .
python examples/01_triangle.py          # 원시 API
python examples/02_scene_viewer.py      # 데모 씬 (마우스 드래그로 회전, 휠로 줌)
python examples/03_render_to_png.py out/
```

## 로블록스에서 같은 씬 보기

1. PC에서 `python examples/02_scene_viewer.py` 실행 (다른 기계에서 접속하려면 `--host 0.0.0.0`).
2. 로블록스 Studio: Game Settings > Security > Allow HTTP Requests 켜기.
3. `roblox/GpuxSceneClient.server.lua`를 ServerScriptService에 Script로 넣고, 맨 위 `URL`을 Python이 닿는 주소의 `/roblox.json`으로 바꾼다.
4. 실행하면 Workspace의 `GpuxScene` 폴더에 Part와 파티클이 생기고 PC 쪽 움직임을 따라간다.

공개된 게임에서는 로블록스 서버가 요청을 보내므로 Python 쪽이 인터넷에서 닿는 주소여야 한다.

## 구조

```
gpux/
  window.py          창과 입력 (glfw)
  math3d.py          함수만 있는 3D 수학 (배치 지원)
  conventions.py     좌표 규약과 로블록스 변환
  gl/                GL 4.5 백엔드: Device, Buffer, Texture, Sampler, Pipeline, BindGroup, Pass
  scene/             엔진 중립 Scene, Emitter, HTTP SceneServer
  render/            Renderer (공개 API만 사용) + GLSL 셰이더
  adapters/roblox.py snapshot → 로블록스용 데이터
roblox/              로블록스 서버 Script
examples/            예제
tests/               pytest (GL 테스트는 화면이 없으면 xvfb-run 필요)
```

## 요구 사항

- Python 3.10+, OpenGL 4.5를 지원하는 GPU 드라이버 (최근 NVIDIA, AMD, Intel 대부분)
