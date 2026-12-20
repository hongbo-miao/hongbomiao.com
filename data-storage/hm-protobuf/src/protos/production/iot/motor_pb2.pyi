from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Optional as _Optional

DESCRIPTOR: _descriptor.FileDescriptor

class Motor(_message.Message):
    __slots__ = ("id", "timestamp_ns", "temperature1", "temperature2", "temperature3", "temperature4", "temperature5")
    ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_NS_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE1_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE2_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE3_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE4_FIELD_NUMBER: _ClassVar[int]
    TEMPERATURE5_FIELD_NUMBER: _ClassVar[int]
    id: str
    timestamp_ns: int
    temperature1: float
    temperature2: float
    temperature3: float
    temperature4: float
    temperature5: float
    def __init__(self, id: _Optional[str] = ..., timestamp_ns: _Optional[int] = ..., temperature1: _Optional[float] = ..., temperature2: _Optional[float] = ..., temperature3: _Optional[float] = ..., temperature4: _Optional[float] = ..., temperature5: _Optional[float] = ...) -> None: ...
