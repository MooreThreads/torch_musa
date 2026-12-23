"""Implement MUSAPythonWrapperCodegen"""

from torch._inductor import config, ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen


class MUSAPythonWrapperCodegen(PythonWrapperCodegen):
    """Generate the Python wrapper for MUSA kernels."""

    @staticmethod
    def create(
        is_subgraph: bool,
        subgraph_name: str | None,
        parent_wrapper: PythonWrapperCodegen | None,
        partition_signatures: ir.GraphPartitionSignature | None = None,
    ) -> PythonWrapperCodegen:
        if is_subgraph:
            # Subgraph wrappers write no header, so the base class' is enough.
            return PythonWrapperCodegen.create(
                is_subgraph, subgraph_name, parent_wrapper, partition_signatures
            )
        return MUSAPythonWrapperCodegen()

    def write_header(self) -> None:
        # The base header imports `nvtx` from `torch.cuda`, which on MUSA is at
        # best a stub without `_device_range_start`/`_device_range_end`. Drop
        # that import and point the name at MTTX, which mirrors the NVTX API.
        with config.patch(annotate_training=False):
            super().write_header()
        if config.annotate_training:
            self.header.writeline("nvtx = torch.musa.mttx")
