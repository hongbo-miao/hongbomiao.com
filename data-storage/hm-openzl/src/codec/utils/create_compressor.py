import openzl.ext as zl


def create_compressor(compression_level: int) -> zl.Compressor:
    compressor = zl.Compressor()
    compressor.set_parameter(zl.CParam.FormatVersion, zl.MAX_FORMAT_VERSION)
    compressor.set_parameter(zl.CParam.CompressionLevel, compression_level)
    compressor.select_starting_graph(zl.graphs.Compress()(compressor))
    return compressor
