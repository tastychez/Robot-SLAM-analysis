"""A sharp window on Retina Macs.

pygame 2 opens its window at half resolution on Retina screens (it drops SDL's
ALLOW_HIGHDPI flag), so macOS stretches it and everything looks blurry. Here we
create the window ourselves through SDL with that flag, draw into a full-resolution
pygame Surface, and copy it to the screen each frame. On other systems, or if
anything goes wrong, it falls back to a normal pygame window.
"""
import ctypes
import glob
import os
import sys

import pygame

SDL_WINDOW_SHOWN = 0x00000004
SDL_WINDOW_ALLOW_HIGHDPI = 0x00002000
SDL_WINDOWPOS_CENTERED = 0x2FFF0000
SDL_RENDERER_ACCELERATED = 0x00000002
SDL_RENDERER_PRESENTVSYNC = 0x00000004
SDL_TEXTUREACCESS_STREAMING = 1


def _pygame_sdl():
    """The SDL2 library pygame itself loaded (so we share its event queue and keyboard state)."""
    base = os.path.dirname(pygame.__file__)
    paths = glob.glob(os.path.join(base, ".dylibs", "libSDL2-2*.dylib"))
    if not paths:
        raise OSError("pygame's SDL2 library not found")
    return ctypes.CDLL(paths[0])


class Window:
    def __init__(self, title, size):
        self.size = size
        self.scale = 1.0
        self._native = False
        if sys.platform == "darwin" and not os.environ.get("SLAM_NO_HIDPI"):
            try:
                self._open_native(title, size)
                self._native = True
            except Exception as exc:     # fall back to the normal (blurry on Retina) window
                print(f"high-DPI window unavailable ({exc}), using a normal window")
        if not self._native:
            self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption(title)

    def _open_native(self, title, size):
        sdl = _pygame_sdl()
        c_void_p, c_int, c_uint32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
        sdl.SDL_CreateWindow.restype = c_void_p
        sdl.SDL_CreateWindow.argtypes = [ctypes.c_char_p, c_int, c_int, c_int, c_int, c_uint32]
        sdl.SDL_CreateRenderer.restype = c_void_p
        sdl.SDL_CreateRenderer.argtypes = [c_void_p, c_int, c_uint32]
        sdl.SDL_GetRendererOutputSize.argtypes = [c_void_p, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
        sdl.SDL_MasksToPixelFormatEnum.restype = c_uint32
        sdl.SDL_MasksToPixelFormatEnum.argtypes = [c_int, c_uint32, c_uint32, c_uint32, c_uint32]
        sdl.SDL_CreateTexture.restype = c_void_p
        sdl.SDL_CreateTexture.argtypes = [c_void_p, c_uint32, c_int, c_int, c_int]
        sdl.SDL_UpdateTexture.argtypes = [c_void_p, c_void_p, c_void_p, c_int]
        sdl.SDL_RenderCopy.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        sdl.SDL_RenderPresent.argtypes = [c_void_p]
        sdl.SDL_RaiseWindow.argtypes = [c_void_p]
        sdl.SDL_DestroyTexture.argtypes = [c_void_p]
        sdl.SDL_DestroyRenderer.argtypes = [c_void_p]
        sdl.SDL_DestroyWindow.argtypes = [c_void_p]

        w, h = size
        win = sdl.SDL_CreateWindow(title.encode(), SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, w, h,
                                   SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI)
        if not win:
            raise RuntimeError("SDL_CreateWindow failed")
        ren = sdl.SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC)
        if not ren:
            sdl.SDL_DestroyWindow(win)
            raise RuntimeError("SDL_CreateRenderer failed")
        ow, oh = c_int(), c_int()
        sdl.SDL_GetRendererOutputSize(ren, ctypes.byref(ow), ctypes.byref(oh))
        self.screen = pygame.Surface((ow.value, oh.value), depth=32)
        fmt = sdl.SDL_MasksToPixelFormatEnum(32, *[m & 0xFFFFFFFF for m in self.screen.get_masks()])
        tex = sdl.SDL_CreateTexture(ren, fmt, SDL_TEXTUREACCESS_STREAMING, ow.value, oh.value)
        if not tex:
            sdl.SDL_DestroyRenderer(ren)
            sdl.SDL_DestroyWindow(win)
            raise RuntimeError("SDL_CreateTexture failed")
        sdl.SDL_RaiseWindow(win)
        self._sdl, self._win, self._ren, self._tex = sdl, win, ren, tex
        self.scale = ow.value / w

    def present(self):
        if not self._native:
            pygame.display.flip()
            return
        sdl = self._sdl
        sdl.SDL_UpdateTexture(self._tex, None, ctypes.c_void_p(self.screen._pixels_address), self.screen.get_pitch())
        sdl.SDL_RenderCopy(self._ren, self._tex, None, None)
        sdl.SDL_RenderPresent(self._ren)

    def close(self):
        if self._native:
            self._sdl.SDL_DestroyTexture(self._tex)
            self._sdl.SDL_DestroyRenderer(self._ren)
            self._sdl.SDL_DestroyWindow(self._win)
            self._native = False
