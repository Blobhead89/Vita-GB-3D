cmake_minimum_required(VERSION 3.10)
if(NOT DEFINED CMAKE_TOOLCHAIN_FILE)
  if(DEFINED ENV{VITASDK})
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VITASDK}/share/vita.toolchain.cmake" CACHE PATH "toolchain file")
  else()
    message(FATAL_ERROR "Please define VITASDK to point to your SDK path!")
  endif()
endif()

project(vita_gb C CXX)
include("${VITASDK}/share/vita.cmake" REQUIRED)

set(IMGUI_VITA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui-vita")

add_executable(${PROJECT_NAME}
  main.cpp
  ${IMGUI_VITA_DIR}/imgui.cpp
  ${IMGUI_VITA_DIR}/imgui_draw.cpp
  ${IMGUI_VITA_DIR}/imgui_impl_vitagl.cpp
  ${IMGUI_VITA_DIR}/imgui_vita_touch.cpp
)
target_include_directories(${PROJECT_NAME} PRIVATE ${IMGUI_VITA_DIR})
target_compile_options(${PROJECT_NAME} PRIVATE
  $<$<CONFIG:Release>:-O3>
  $<$<CONFIG:Release>:-ffast-math>
)
target_link_libraries(${PROJECT_NAME}
  vitaGL vitashark SceShaccCgExt SceShaccCg_stub taihen_stub SceGxm_stub SceDisplay_stub
  SceCtrl_stub SceTouch_stub ScePower_stub SceMotion_stub SceAudio_stub
  SceKernelThreadMgr_stub SceKernelDmacMgr_stub SceCommonDialog_stub
  SceAppMgr_stub SceAppUtil_stub SceIofilemgr_stub
  mathneon stdc++ m c
)

vita_create_self(${PROJECT_NAME}.self ${PROJECT_NAME})
vita_create_vpk(${PROJECT_NAME}.vpk "VTGB00001" ${PROJECT_NAME}.self
  VERSION 01.00
  NAME "Vita Peanut-GB"
  FILE "${CMAKE_CURRENT_SOURCE_DIR}/sce_sys/icon0.png" sce_sys/icon0.png
  FILE "${CMAKE_CURRENT_SOURCE_DIR}/sce_sys/livearea/contents/bg.png" sce_sys/livearea/contents/bg.png
  FILE "${CMAKE_CURRENT_SOURCE_DIR}/sce_sys/livearea/contents/startup.png" sce_sys/livearea/contents/startup.png
  FILE "${CMAKE_CURRENT_SOURCE_DIR}/sce_sys/livearea/contents/template.xml" sce_sys/livearea/contents/template.xml
)
