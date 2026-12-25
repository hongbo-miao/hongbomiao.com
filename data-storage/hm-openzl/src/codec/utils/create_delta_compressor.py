import openzl.ext as zl


class DeltaGraph(zl.FunctionGraph):
    def function_graph_description(self) -> zl.FunctionGraphDescription:
        return zl.FunctionGraphDescription(
            input_type_masks=[zl.TypeMask.Numeric],
            last_input_is_variable=True,
        )

    def graph(self, state: zl.GraphState) -> None:
        for column_edge in state.edges:
            (delta_edge,) = column_edge.run_node(zl.nodes.DeltaInt().base_node)
            zl.graphs.Compress().set_destination(delta_edge)


def create_delta_compressor(compression_level: int) -> zl.Compressor:
    compressor = zl.Compressor()
    compressor.set_parameter(zl.CParam.FormatVersion, zl.MAX_FORMAT_VERSION)
    compressor.set_parameter(zl.CParam.CompressionLevel, compression_level)
    compressor.select_starting_graph(compressor.register_function_graph(DeltaGraph()))
    return compressor
