#pragma once

#include "CoreMinimal.h"

class FSocket;

enum class EMessage : uint32 { Scene = 1, Render = 2, SceneReady = 3, Images = 4 };

// Serves one local client at a time. Each message is a uint32 type, a uint32
// payload size, then the payload. All numbers are little-endian.
class FRenderServer {
 public:
  ~FRenderServer();

  bool Listen(int32 Port);
  // Returns true when a whole message was read; waits at most a few milliseconds for one to start.
  bool Receive(EMessage& Type, TArray<uint8>& Payload);
  void Send(EMessage Type, const TArray<uint8>& Payload);
  void Disconnect();

 private:
  bool ReadExactly(uint8* Data, int32 Size);
  bool SendExactly(const uint8* Data, int32 Size);

  FSocket* Listener = nullptr;
  FSocket* Client = nullptr;
};
