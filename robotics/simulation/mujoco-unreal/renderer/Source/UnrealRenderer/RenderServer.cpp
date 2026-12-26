#include "RenderServer.h"

#include "Common/TcpSocketBuilder.h"
#include "SocketSubsystem.h"
#include "Sockets.h"

namespace {
constexpr uint32 MaxPayloadSize = 1u << 30;
// A client that stalls in the middle of a message would otherwise freeze the window.
const FTimespan StallTimeout = FTimespan::FromSeconds(2);

struct FHeader {
  EMessage Type;
  uint32 PayloadSize;
};

void CloseSocket(FSocket*& Socket) {
  if (Socket) {
    Socket->Close();
    ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(Socket);
    Socket = nullptr;
  }
}
}  // namespace

FRenderServer::~FRenderServer() {
  CloseSocket(Client);
  CloseSocket(Listener);
}

bool FRenderServer::Listen(int32 Port) {
  Listener = FTcpSocketBuilder(TEXT("RenderServer"))
                 .AsReusable()
                 .BoundToEndpoint(FIPv4Endpoint(FIPv4Address::InternalLoopback, Port))
                 .Listening(1);
  return Listener != nullptr;
}

bool FRenderServer::Receive(EMessage& Type, TArray<uint8>& Payload) {
  if (!Client) {
    bool bPending = false;
    if (!Listener || !Listener->WaitForPendingConnection(bPending, FTimespan::Zero()) ||
        !bPending) {
      return false;
    }
    Client = Listener->Accept(TEXT("RenderClient"));
    if (!Client) {
      return false;
    }
    Client->SetNonBlocking(true);
    Client->SetNoDelay(true);
    UE_LOG(LogTemp, Display, TEXT("Client connected"));
  }
  if (!Client->Wait(ESocketWaitConditions::WaitForRead, FTimespan::FromMilliseconds(5))) {
    return false;
  }
  FHeader Header;
  if (!ReadExactly(reinterpret_cast<uint8*>(&Header), sizeof(Header))) {
    return false;
  }
  if (Header.PayloadSize > MaxPayloadSize) {
    UE_LOG(LogTemp, Error, TEXT("Payload of %u bytes is too large"), Header.PayloadSize);
    Disconnect();
    return false;
  }
  Type = Header.Type;
  Payload.SetNumUninitialized(Header.PayloadSize);
  return ReadExactly(Payload.GetData(), Payload.Num());
}

void FRenderServer::Send(EMessage Type, const TArray<uint8>& Payload) {
  const FHeader Header{Type, static_cast<uint32>(Payload.Num())};
  if (SendExactly(reinterpret_cast<const uint8*>(&Header), sizeof(Header))) {
    SendExactly(Payload.GetData(), Payload.Num());
  }
}

void FRenderServer::Disconnect() {
  CloseSocket(Client);
  UE_LOG(LogTemp, Display, TEXT("Client disconnected"));
}

bool FRenderServer::ReadExactly(uint8* Data, int32 Size) {
  while (Size > 0) {
    int32 Count = 0;
    if (!Client->Wait(ESocketWaitConditions::WaitForRead, StallTimeout) ||
        !Client->Recv(Data, Size, Count) || Count <= 0) {
      Disconnect();
      return false;
    }
    Data += Count;
    Size -= Count;
  }
  return true;
}

bool FRenderServer::SendExactly(const uint8* Data, int32 Size) {
  while (Size > 0) {
    int32 Count = 0;
    if (!Client->Wait(ESocketWaitConditions::WaitForWrite, StallTimeout) ||
        !Client->Send(Data, Size, Count) || Count <= 0) {
      Disconnect();
      return false;
    }
    Data += Count;
    Size -= Count;
  }
  return true;
}
