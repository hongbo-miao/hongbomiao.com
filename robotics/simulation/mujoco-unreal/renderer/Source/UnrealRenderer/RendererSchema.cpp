// Unreal only compiles .cpp files, so include the code generated from renderer.capnp here.
#include "CapnProto.h"

THIRD_PARTY_INCLUDES_START
#include "schemas/renderer.capnp.c++"  // NOLINT(build/include)
THIRD_PARTY_INCLUDES_END
