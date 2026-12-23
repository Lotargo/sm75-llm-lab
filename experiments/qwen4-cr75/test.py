from start import *
import hashlib,random,ctypes
def free():
 a=(ctypes.c_ulonglong*8)()
 a[0]=64
 ctypes.windll.kernel32.GlobalMemoryStatusEx(a)
 return a[2]>>20,a[4]>>20
