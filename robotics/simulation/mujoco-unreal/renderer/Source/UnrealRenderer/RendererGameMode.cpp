#include "RendererGameMode.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/SkyLightComponent.h"
#include "Engine/DirectionalLight.h"
#include "Engine/SkyLight.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/SpectatorPawn.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "ProceduralMeshComponent.h"
#if WITH_EDITOR
#include "ShaderCompiler.h"
#endif

struct FSceneMesh {
  TArray<FVector> Positions;
  TArray<FVector> Normals;
  TArray<int32> Triangles;
};

namespace {
constexpr int32 WarmupTicks = 30;
constexpr int32 MaxCameras = 8;
constexpr uint32 MaxImageSide = 4096;
// In centimetres. The default of 10 cuts holes in the fingers and the cube in the wrist camera.
constexpr float NearClippingPlane = 1.0f;

// MuJoCo is right-handed in metres and Unreal is left-handed in centimetres,
// both Z-up, so mirror Y.
FVector ToUnrealDirection(const FVector& V) { return FVector(V.X, -V.Y, V.Z); }

FVector ToUnrealPosition(const FVector& V) { return 100.0 * ToUnrealDirection(V); }

FTransform GeomTransform(Pose::Reader Pose) {
  return FTransform(FQuat(-Pose.getQx(), Pose.getQy(), -Pose.getQz(), Pose.getQw()).GetNormalized(),
                    ToUnrealPosition(FVector(Pose.getX(), Pose.getY(), Pose.getZ())));
}

// A MuJoCo camera looks along -Z with +Y up; an Unreal camera looks along +X with +Z up.
FTransform CameraTransform(Pose::Reader Pose) {
  const FQuat Rotation(Pose.getQx(), Pose.getQy(), Pose.getQz(), Pose.getQw());
  const FVector Forward = ToUnrealDirection(Rotation.RotateVector(FVector(0, 0, -1)));
  const FVector Up = ToUnrealDirection(Rotation.RotateVector(FVector(0, 1, 0)));
  return FTransform(FRotationMatrix::MakeFromXZ(Forward, Up).ToQuat(),
                    ToUnrealPosition(FVector(Pose.getX(), Pose.getY(), Pose.getZ())));
}

bool ParseMeshes(capnp::List<Mesh>::Reader Source, TArray<FSceneMesh>& Meshes) {
  for (const Mesh::Reader SourceMesh : Source) {
    const capnp::List<float>::Reader V = SourceMesh.getVertices();
    if (V.size() % 18 != 0) {
      return false;
    }
    FSceneMesh& Mesh = Meshes.AddDefaulted_GetRef();
    for (uint32 I = 0; I < V.size(); I += 6) {
      Mesh.Triangles.Add(Mesh.Positions.Num());
      Mesh.Positions.Add(ToUnrealPosition(FVector(V[I], V[I + 1], V[I + 2])));
      Mesh.Normals.Add(ToUnrealDirection(FVector(V[I + 3], V[I + 4], V[I + 5])));
    }
  }
  return true;
}
}  // namespace

ARendererGameMode::ARendererGameMode() {
  PrimaryActorTick.bCanEverTick = true;
  DefaultPawnClass = ASpectatorPawn::StaticClass();
}

void ARendererGameMode::BeginPlay() {
  Super::BeginPlay();
  SpawnLights();
  int32 Port = 5555;
  FParse::Value(FCommandLine::Get(), TEXT("RenderPort="), Port);
  if (Server.Listen(Port)) {
    UE_LOG(LogTemp, Display, TEXT("Render server listening on port %d"), Port);
  } else {
    UE_LOG(LogTemp, Error, TEXT("Cannot listen on port %d"), Port);
  }
}

void ARendererGameMode::SpawnLights() {
  ADirectionalLight* Sun =
      GetWorld()->SpawnActor<ADirectionalLight>(FVector::ZeroVector, FRotator(-50, 35, 0));
  Sun->SetMobility(EComponentMobility::Movable);
  UDirectionalLightComponent* SunLight = Cast<UDirectionalLightComponent>(Sun->GetLightComponent());
  SunLight->SetIntensity(6.0f);
  SunLight->SetAtmosphereSunLight(true);

  AActor* Sky = GetWorld()->SpawnActor<AActor>();
  USkyAtmosphereComponent* Atmosphere = NewObject<USkyAtmosphereComponent>(Sky);
  Sky->SetRootComponent(Atmosphere);
  Atmosphere->RegisterComponent();

  ASkyLight* SkyLight = GetWorld()->SpawnActor<ASkyLight>();
  SkyLight->GetLightComponent()->SetMobility(EComponentMobility::Movable);
  SkyLight->GetLightComponent()->SetRealTimeCapture(true);
}

void ARendererGameMode::Tick(float DeltaSeconds) {
  Super::Tick(DeltaSeconds);
  if (RemainingWarmupTicks > 0) {
    WarmUp();
    return;
  }
  TArray<uint64> Words;
  if (!Server.Receive(Words)) {
    return;
  }
  bool bHandled = false;
  // Cap'n Proto throws while reading a malformed message.
  const auto Exception = kj::runCatchingExceptions([&]() {
    capnp::FlatArrayMessageReader Reader(
        kj::arrayPtr(reinterpret_cast<const capnp::word*>(Words.GetData()), Words.Num()));
    bHandled = Handle(Reader.getRoot<Message>());
  });
  if (!bHandled || Exception != nullptr) {
    UE_LOG(LogTemp, Error, TEXT("Invalid message"));
    Server.Disconnect();
  }
}

bool ARendererGameMode::Handle(Message::Reader Message) {
  switch (Message.which()) {
    case Message::SCENE:
      return LoadScene(Message.getScene());
    case Message::RENDER:
      return Render(Message.getRender());
    default:
      return false;
  }
}

bool ARendererGameMode::LoadScene(Scene::Reader Scene) {
  TArray<FSceneMesh> Meshes;
  if (!ParseMeshes(Scene.getMeshes(), Meshes)) {
    return false;
  }

  if (SceneActor) {
    SceneActor->Destroy();
  }
  Geoms.Reset();
  Cameras.Reset();
  DepthCameras.Reset();
  bFirstFrame = true;
  SceneActor = GetWorld()->SpawnActor<AActor>();
  SceneActor->SetRootComponent(NewObject<USceneComponent>(SceneActor));
  SceneActor->GetRootComponent()->RegisterComponent();

  for (const Geom::Reader Geom : Scene.getGeoms()) {
    if (!AddGeom(Geom, Meshes)) {
      return false;
    }
  }
  for (const Camera::Reader Camera : Scene.getCameras()) {
    if (!AddCamera(Camera)) {
      return false;
    }
  }
  UE_LOG(LogTemp, Display, TEXT("Loaded %d geoms and %d cameras"), Geoms.Num(), Cameras.Num());
  capnp::MallocMessageBuilder Reply;
  Reply.initRoot<Message>().setSceneReady();
  Server.Send(Reply);
  return true;
}

bool ARendererGameMode::AddGeom(Geom::Reader Geom, const TArray<FSceneMesh>& Meshes) {
  const uint32 MeshIndex = Geom.getMesh();
  if (MeshIndex >= static_cast<uint32>(Meshes.Num())) {
    return false;
  }
  const FSceneMesh& Mesh = Meshes[MeshIndex];
  UProceduralMeshComponent* Component = NewObject<UProceduralMeshComponent>(SceneActor);
  Component->SetupAttachment(SceneActor->GetRootComponent());
  Component->SetCollisionEnabled(ECollisionEnabled::NoCollision);
  Component->RegisterComponent();
  Component->CreateMeshSection(0, Mesh.Positions, Mesh.Triangles, Mesh.Normals, {}, {}, {}, false);
  UMaterialInterface* Material =
      LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial"));
  UMaterialInstanceDynamic* Instance = UMaterialInstanceDynamic::Create(Material, Component);
  // MuJoCo colours are sRGB and Unreal materials are linear.
  const FLinearColor Srgb(Geom.getRed(), Geom.getGreen(), Geom.getBlue());
  Instance->SetVectorParameterValue(TEXT("Color"),
                                    FLinearColor::FromSRGBColor(Srgb.ToFColor(false)));
  Component->SetMaterial(0, Instance);
  Geoms.Add(Component);
  return true;
}

bool ARendererGameMode::AddCamera(Camera::Reader Camera) {
  const uint32 Width = Camera.getWidth();
  const uint32 Height = Camera.getHeight();
  if (Width < 1 || Height < 1 || Width > MaxImageSide || Height > MaxImageSide ||
      Cameras.Num() == MaxCameras) {
    return false;
  }
  const double HalfFovY = FMath::DegreesToRadians(Camera.getFovY()) / 2;

  USceneCaptureComponent2D* Capture = NewObject<USceneCaptureComponent2D>(SceneActor);
  Capture->SetupAttachment(SceneActor->GetRootComponent());
  Capture->bCaptureEveryFrame = false;
  Capture->bCaptureOnMovement = false;
  Capture->bAlwaysPersistRenderingState = true;  // Lumen needs history
  Capture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
  Capture->bOverride_CustomNearClippingPlane = true;
  Capture->CustomNearClippingPlane = NearClippingPlane;
  Capture->FOVAngle =
      FMath::RadiansToDegrees(2 * FMath::Atan(FMath::Tan(HalfFovY) * Width / Height));
  // Fixed exposure and no blur, so the same state gives the same brightness.
  Capture->ShowFlags.SetMotionBlur(false);
  Capture->PostProcessSettings.bOverride_AutoExposureMethod = true;
  Capture->PostProcessSettings.AutoExposureMethod = AEM_Manual;
  Capture->PostProcessSettings.bOverride_AutoExposureApplyPhysicalCameraExposure = true;
  Capture->PostProcessSettings.AutoExposureApplyPhysicalCameraExposure = false;
  Capture->PostProcessSettings.bOverride_AutoExposureBias = true;
  Capture->PostProcessSettings.AutoExposureBias = -2.0f;
  Capture->TextureTarget = NewObject<UTextureRenderTarget2D>(Capture);
  Capture->TextureTarget->InitCustomFormat(Width, Height, PF_B8G8R8A8, false);
  Capture->RegisterComponent();
  Cameras.Add(Capture);
  DepthCameras.Add(nullptr);
  if (Camera.getDepth()) {
    AddDepthCamera(Capture);
  }
  return true;
}

void ARendererGameMode::AddDepthCamera(USceneCaptureComponent2D* Camera) {
  USceneCaptureComponent2D* Capture = NewObject<USceneCaptureComponent2D>(SceneActor);
  Capture->SetupAttachment(Camera);
  Capture->bCaptureEveryFrame = false;
  Capture->bCaptureOnMovement = false;
  Capture->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;
  Capture->bOverride_CustomNearClippingPlane = true;
  Capture->CustomNearClippingPlane = NearClippingPlane;
  Capture->FOVAngle = Camera->FOVAngle;
  // Smoothing would mix the distances at the edges of objects.
  Capture->ShowFlags.SetAntiAliasing(false);
  Capture->ShowFlags.SetLighting(false);
  Capture->TextureTarget = NewObject<UTextureRenderTarget2D>(Capture);
  Capture->TextureTarget->InitCustomFormat(Camera->TextureTarget->SizeX,
                                           Camera->TextureTarget->SizeY, PF_R32_FLOAT, true);
  Capture->RegisterComponent();
  DepthCameras.Last() = Capture;
}

bool ARendererGameMode::Render(Render::Reader Request) {
  const capnp::List<Pose>::Reader GeomPoses = Request.getGeoms();
  const capnp::List<Pose>::Reader CameraPoses = Request.getCameras();
  if (GeomPoses.size() != static_cast<uint32>(Geoms.Num()) ||
      CameraPoses.size() != static_cast<uint32>(Cameras.Num())) {
    return false;
  }
  for (int32 I = 0; I < Geoms.Num(); ++I) {
    Geoms[I]->SetWorldTransform(GeomTransform(GeomPoses[I]));
  }
  for (int32 I = 0; I < Cameras.Num(); ++I) {
    Cameras[I]->SetWorldTransform(CameraTransform(CameraPoses[I]));
  }
  GetWorld()->SendAllEndOfFrameUpdates();

  Frame = Request.getFrame();
  Time = Request.getTime();
  if (!bFirstFrame) {
    return SendImages();
  }
  bFirstFrame = false;
  RemainingWarmupTicks = WarmupTicks;
  // Start the window at the first camera; the user can fly from there.
  APlayerController* Player = GetWorld()->GetFirstPlayerController();
  if (Player && Player->GetPawn() && Cameras.Num() > 0) {
    Player->GetPawn()->SetActorLocation(Cameras[0]->GetComponentLocation());
    Player->SetControlRotation(Cameras[0]->GetComponentRotation());
  }
  return true;
}

// Materials compile when first drawn, and the sky light and Lumen need some frames
// to settle, so the first images are only sent after that.
void ARendererGameMode::WarmUp() {
  CaptureImages();
#if WITH_EDITOR
  if (GShaderCompilingManager) {
    GShaderCompilingManager->FinishAllCompilation();
  }
#endif
  if (--RemainingWarmupTicks == 0 && !SendImages()) {
    Server.Disconnect();
  }
}

void ARendererGameMode::CaptureImages() {
  for (USceneCaptureComponent2D* Camera : Cameras) {
    Camera->CaptureScene();
  }
  for (USceneCaptureComponent2D* Camera : DepthCameras) {
    if (Camera) {
      Camera->CaptureScene();
    }
  }
}

bool ARendererGameMode::SendImages() {
  CaptureImages();
  capnp::MallocMessageBuilder Reply;
  Images::Builder Images = Reply.initRoot<Message>().initImages();
  Images.setFrame(Frame);
  Images.setTime(Time);
  capnp::List<capnp::Data>::Builder Pixels = Images.initPixels(Cameras.Num());
  for (int32 I = 0; I < Cameras.Num(); ++I) {
    const UTextureRenderTarget2D* Target = Cameras[I]->TextureTarget;
    // Reads straight into the message.
    capnp::Data::Builder Image = Pixels.init(I, Target->SizeX * Target->SizeY * sizeof(FColor));
    if (!Cameras[I]->TextureTarget->GameThread_GetRenderTargetResource()->ReadPixelsPtr(
            reinterpret_cast<FColor*>(Image.begin()))) {
      return false;
    }
  }
  capnp::List<capnp::Data>::Builder Depths = Images.initDepths(Cameras.Num());
  for (int32 I = 0; I < DepthCameras.Num(); ++I) {
    if (!DepthCameras[I]) {
      continue;
    }
    UTextureRenderTarget2D* Target = DepthCameras[I]->TextureTarget;
    TArray<FLinearColor> Centimetres;
    if (!Target->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Centimetres)) {
      return false;
    }
    capnp::Data::Builder Depth = Depths.init(I, Centimetres.Num() * sizeof(uint16));
    uint16* Millimetres = reinterpret_cast<uint16*>(Depth.begin());
    for (const FLinearColor& Pixel : Centimetres) {
      const float Value = FMath::RoundToFloat(Pixel.R * 10.0f);
      *Millimetres++ = Value <= MAX_uint16 ? static_cast<uint16>(Value) : 0;
    }
  }
  Server.Send(Reply);
  return true;
}
