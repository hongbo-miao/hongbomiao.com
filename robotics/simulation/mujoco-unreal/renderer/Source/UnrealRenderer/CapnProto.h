#pragma once

#include "CoreMinimal.h"

// Unreal's check macro breaks a function of the same name in Cap'n Proto.
#pragma push_macro("check")
#undef check
THIRD_PARTY_INCLUDES_START
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <kj/exception.h>
#include <kj/io.h>

#include "schemas/renderer.capnp.h"
THIRD_PARTY_INCLUDES_END
#pragma pop_macro("check")
