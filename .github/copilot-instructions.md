# PS Vita (vitaGL) Development Rules
- Target platform is Sony PS Vita using `vitaSDK` and `vitaGL`.
- Always initialize graphics with `vglInit(0x100000);` followed by `glMatrixMode(GL_PROJECTION); glLoadIdentity(); glOrtho(0, 960, 544, 0, -1, 1); glMatrixMode(GL_MODELVIEW); glLoadIdentity();`.
- Do NOT call `vglEnd()` or `glViewport()`.
- For textures in immediate mode, use `GL_RGBA` + `GL_UNSIGNED_BYTE` and NEVER call `glColor3f` inside a textured `glBegin(GL_QUADS)` block (use only `glTexCoord2i`/`glTexCoord2f` + `glVertex3f`, matching `~/vitaGL/samples/immediate_mode_texture/main.c`).
- Keep `CMakeLists.txt` linking: `vitaGL vitashark SceShaccCgExt SceShaccCg_stub taihen_stub SceGxm_stub SceDisplay_stub SceCtrl_stub SceIofilemgr_stub SceKernelDmacMgr_stub SceCommonDialog_stub SceAppMgr_stub mathneon stdc++ m c`.
