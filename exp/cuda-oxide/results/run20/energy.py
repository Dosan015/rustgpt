"""Prints GPU 0's NVML total energy counter (mJ since driver load) and SM clock (MHz). Read-only."""
import ctypes
nv = ctypes.CDLL("libnvidia-ml.so.1")
assert nv.nvmlInit_v2() == 0
h = ctypes.c_void_p()
assert nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0
e = ctypes.c_ulonglong()
assert nv.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(e)) == 0
c = ctypes.c_uint()
nv.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(c))  # NVML_CLOCK_SM
print(e.value, c.value)
nv.nvmlShutdown()
