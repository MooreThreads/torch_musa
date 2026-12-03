# pylint: disable=C0116,W0223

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
            return PythonWrapperCodegen.create(
                is_subgraph, subgraph_name, parent_wrapper, partition_signatures
            )
        return MUSAPythonWrapperCodegen()

    def write_header(self) -> None:
        super().write_header()
        if config.annotate_training:
            self.header.writeline("nvtx = torch.musa.mttx")
