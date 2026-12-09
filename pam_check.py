"""Password check through PAM via ctypes (no third-party deps).

Used on macOS, where `sudo -S` tries Touch ID first (pam_tid in /etc/pam.d/sudo_local) and
blocks until it times out instead of reading the password. The `chkpasswd` service is plain
pam_opendirectory, so it checks the account password directly. The password never appears
on a command line.
"""
import ctypes
import ctypes.util
import getpass
import sys

PAM_PROMPT_ECHO_OFF = 1
PAM_PROMPT_ECHO_ON = 2
PAM_SUCCESS = 0


class _Message(ctypes.Structure):
    _fields_ = [("msg_style", ctypes.c_int), ("msg", ctypes.c_char_p)]


class _Response(ctypes.Structure):
    _fields_ = [("resp", ctypes.c_char_p), ("resp_retcode", ctypes.c_int)]


_CONV = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(_Message)),
                         ctypes.POINTER(ctypes.POINTER(_Response)), ctypes.c_void_p)


class _Conv(ctypes.Structure):
    _fields_ = [("conv", _CONV), ("appdata_ptr", ctypes.c_void_p)]


def _libs():
    pam = ctypes.CDLL(ctypes.util.find_library("pam") or "/usr/lib/libpam.2.dylib")
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    libc.calloc.restype = ctypes.c_void_p
    libc.calloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    libc.strdup.restype = ctypes.c_void_p
    libc.strdup.argtypes = [ctypes.c_char_p]
    pam.pam_start.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_Conv),
                              ctypes.POINTER(ctypes.c_void_p)]
    pam.pam_authenticate.argtypes = [ctypes.c_void_p, ctypes.c_int]
    pam.pam_acct_mgmt.argtypes = [ctypes.c_void_p, ctypes.c_int]
    pam.pam_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return pam, libc


def pam_authenticate(password: str, user: str | None = None, service: str = "chkpasswd") -> bool:
    """True if `password` is the account password of `user` (default: the current user)."""
    if not password:
        return False
    pam, libc = _libs()
    pw = password.encode()

    @_CONV
    def conv(n, msgs, resp, _data):
        arr = libc.calloc(n, ctypes.sizeof(_Response))
        if not arr:
            return 5  # PAM_BUF_ERR
        out = ctypes.cast(arr, ctypes.POINTER(_Response))
        for i in range(n):
            if msgs[i].contents.msg_style in (PAM_PROMPT_ECHO_OFF, PAM_PROMPT_ECHO_ON):
                out[i].resp = ctypes.cast(libc.strdup(pw), ctypes.c_char_p)
                out[i].resp_retcode = 0
        resp[0] = out
        return PAM_SUCCESS

    handle = ctypes.c_void_p()
    conv_s = _Conv(conv, None)
    rc = pam.pam_start(service.encode(), (user or getpass.getuser()).encode(),
                       ctypes.byref(conv_s), ctypes.byref(handle))
    if rc != PAM_SUCCESS:
        return False
    try:
        rc = pam.pam_authenticate(handle, 0)
        if rc == PAM_SUCCESS:
            rc = pam.pam_acct_mgmt(handle, 0)
        return rc == PAM_SUCCESS
    finally:
        pam.pam_end(handle, rc)


def available() -> bool:
    return sys.platform == "darwin"
