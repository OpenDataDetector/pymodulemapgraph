from .libs import pybindmmg


class CudaException(Exception):
    pass


class CudaDevice:
    @staticmethod
    def synchronize():
        pybindmmg.cuda_device_synchronize()

    @staticmethod
    def show_last_error(throw: bool = False, print_error: bool = True) -> int:
        if pybindmmg.cuda_get_last_error is None:
            return 0  # Python is shutting down, ignore
        if code := pybindmmg.cuda_get_last_error(print_error=print_error) and throw:
            raise CudaException(
                f"CUDA error detected{'(see above for details)' if print_error else ''}"
            )
        return code

    @staticmethod
    def set_device(device: int = 0) -> None:
        pybindmmg.cuda_set_device(device)
