#pragma once

#include "CoreMinimal.h"

class FSocket;

namespace capnp {
class MessageBuilder;
}

// Serves one local client at a time. Each message is a little-endian uint32 size
// in bytes, then a Message from renderer.capnp.
class FRenderServer {
 public:
  ~FRenderServer();

  bool Listen(int32 Port);
  // Returns true when a whole message was read; waits at most a few milliseconds for one to start.
  // The message is in 8-byte words, because Cap'n Proto reads it in place.
  bool Receive(TArray<uint64>& Message);
  void Send(capnp::MessageBuilder& Message);
  void Disconnect();

 private:
  bool ReadExactly(uint8* Data, int32 Size);
  bool SendExactly(const uint8* Data, int32 Size);

  FSocket* Listener = nullptr;
  FSocket* Client = nullptr;
};
