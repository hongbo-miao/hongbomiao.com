#include "RenderServer.h"

#include "CapnProto.h"
#include "Common/TcpSocketBuilder.h"
#include "SocketSubsystem.h"
#include "Sockets.h"

namespace {
// Cap'n Proto refuses to read more than this by default.
constexpr uint32 MaxMessageSize = 64u << 20;
// A client that stalls in the middle of a message would otherwise freeze the window.
const FTimespan StallTimeout = FTimespan::FromSeconds(2);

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

bool FRenderServer::Receive(TArray<uint64>& Message) {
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
  uint32 Size = 0;
  if (!ReadExactly(reinterpret_cast<uint8*>(&Size), sizeof(Size))) {
    return false;
  }
  if (Size > MaxMessageSize || Size % sizeof(uint64) != 0) {
    UE_LOG(LogTemp, Error, TEXT("Invalid message size: %u bytes"), Size);
    Disconnect();
    return false;
  }
  Message.SetNumUninitialized(Size / sizeof(uint64));
  return ReadExactly(reinterpret_cast<uint8*>(Message.GetData()), Size);
}

void FRenderServer::Send(capnp::MessageBuilder& Message) {
  // Writes straight from the message, so the images are not copied first.
  struct FStream : kj::OutputStream {
    explicit FStream(FRenderServer& InServer) : Server(InServer) {}
    void write(const void* Data, size_t Size) override {
      bConnected = bConnected && Server.SendExactly(static_cast<const uint8*>(Data), Size);
    }
    FRenderServer& Server;
    bool bConnected = true;
  };
  FStream Stream(*this);
  const uint32 Size = capnp::computeSerializedSizeInWords(Message) * sizeof(capnp::word);
  Stream.write(&Size, sizeof(Size));
  capnp::writeMessage(Stream, Message);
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
