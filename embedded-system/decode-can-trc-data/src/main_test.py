from pathlib import Path

import can
import cantools
import pyarrow.parquet as pq
from main import TrcUtil

DBC = (
    'VERSION ""\n'
    "BU_: BMS\n"
    "BO_ 100 Battery: 8 BMS\n"
    ' SG_ Voltage : 0|16@1+ (0.1,0) [0|6553.5] "V" BMS\n'
)


class TestTrcUtil:
    def test_decodes_trc_file_to_parquet(self, tmp_path: Path) -> None:
        dbc = cantools.db.load_string(DBC, "dbc")
        trc_path = tmp_path / "can.trc"
        with can.TRCWriter(trc_path, channel=1) as writer:
            writer.on_message_received(
                can.Message(
                    timestamp=1.0,
                    arbitration_id=100,
                    is_extended_id=False,
                    channel=0,
                    data=dbc.encode_message("Battery", {"Voltage": 48.5}),
                ),
            )

        TrcUtil.process_file(
            trc_path,
            {"bms": dbc},
            {"1": {"can_logger_channel_id": "1", "type": "bms", "id": "1"}},
            tmp_path,
            buffer_size=10,
            parquet_compression_method="zstd",
            parquet_compression_level=1,
        )

        rows = pq.read_table(tmp_path / "bms.parquet").to_pylist()
        assert [row["Battery.Voltage"] for row in rows] == [48.5]
