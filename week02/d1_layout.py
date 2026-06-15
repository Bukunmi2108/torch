import torch

def explain_layout(t: torch.Tensor) -> dict:
    return {
        "shape": tuple(t.shape), 
        "stride": t.stride(), 
        "offset": t.storage_offset(), 
        "contiguous": t.is_contiguous(), 
        "numel": t.numel(), 
        "storage_size": len(t.untyped_storage()) // t.element_size()
    }


def index_to_storage(t: torch.Tensor, idx: tuple[int, ...]) -> int:
    offset = t.storage_offset()
    strides = t.stride()
    total_stride_offset = sum(i * s for i, s in zip(idx, strides))
    return offset + total_stride_offset


def shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.data_ptr() == b.data_ptr()