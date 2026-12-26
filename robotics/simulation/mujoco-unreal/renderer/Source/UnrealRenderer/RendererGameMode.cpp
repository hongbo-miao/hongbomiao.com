#include "RendererGameMode.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/SkyLightComponent.h"
#include "Dom/JsonObject.h"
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
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#if WITH_EDITOR
#include "ShaderCompiler.h"
#endif

struct FSceneMesh {
  TArray<FVector> Positions;
  TArray<FVector> Normals;
  TArray<int32> Triangles;
};

namespace {
constexpr int32 PoseSize = 7;  // position xyz, quaternion wxyz
constexpr int32 StampSize = sizeof(uint64) + sizeof(double);
constexpr int32 WarmupTicks = 30;
constexpr int32 MaxCameras = 8;
constexpr int32 MaxImageSide = 4096;

// MuJoCo is right-handed in metres and Unreal is left-handed in centimetres,
// both Z-up, so mirror Y.
FVector ToUnrealDirection(const FVector& V) { return FVector(V.X, -V.Y, V.Z); }

FVector ToUnrealPosition(const float* P) {
  return 100.0 * ToUnrealDirection(FVector(P[0], P[1], P[2]));
}

FTransform GeomTransform(const float* Pose) {
  return FTransform(FQuat(-Pose[4], Pose[5], -Pose[6], Pose[3]).GetNormalized(),
                    ToUnrealPosition(Pose));
}

// A MuJoCo camera looks along -Z with +Y up; an Unreal camera looks along +X with +Z up.
FTransform CameraTransform(const float* Pose) {
  const FQuat Rotation(Pose[4], Pose[5], Pose[6], Pose[3]);
  const FVector Forward = ToUnrealDirection(Rotation.RotateVector(FVector(0, 0, -1)));
  const FVector Up = ToUnrealDirection(Rotation.RotateVector(FVector(0, 1, 0)));
  return FTransform(FRotationMatrix::MakeFromXZ(Forward, Up).ToQuat(), ToUnrealPosition(Pose));
}

// Payload: uint32 JSON size, JSON, then position and normal (6 floats) per vertex.
// Every three vertices form a triangle.
bool ParseScene(const TArray<uint8>& Payload, TSharedPtr<FJsonObject>& Scene,
                TArray<FSceneMesh>& Meshes) {
  uint32 JsonSize = 0;
  if (Payload.Num() < static_cast<int32>(sizeof(JsonSize))) {
    return false;
  }
  FMemory::Memcpy(&JsonSize, Payload.GetData(), sizeof(JsonSize));
  const int64 VertexStart = sizeof(JsonSize) + static_cast<int64>(JsonSize);
  if (VertexStart > Payload.Num()) {
    return false;
  }
  const FUTF8ToTCHAR Json(reinterpret_cast<const ANSICHAR*>(Payload.GetData() + sizeof(JsonSize)),
                          JsonSize);
  if (!FJsonSerializer::Deserialize(
          TJsonReaderFactory<>::Create(FString(Json.Length(), Json.Get())), Scene) ||
      !Scene) {
    return false;
  }

  TArray<float> Vertices;
  Vertices.SetNumUninitialized((Payload.Num() - VertexStart) / sizeof(float));
  FMemory::Memcpy(Vertices.GetData(), Payload.GetData() + VertexStart,
                  Vertices.Num() * sizeof(float));
  int64 Offset = 0;
  for (const TSharedPtr<FJsonValue>& Value : Scene->GetArrayField(TEXT("meshes"))) {
    const int32 Count = Value->AsObject()->GetIntegerField(TEXT("vertex_count"));
    if (Count < 0 || Count % 3 != 0 || Offset + 6ll * Count > Vertices.Num()) {
      return false;
    }
    FSceneMesh& Mesh = Meshes.AddDefaulted_GetRef();
    for (int32 I = 0; I < Count; ++I, Offset += 6) {
      const float* V = &Vertices[Offset];
      Mesh.Positions.Add(ToUnrealPosition(V));
      Mesh.Normals.Add(ToUnrealDirection(FVector(V[3], V[4], V[5])));
      Mesh.Triangles.Add(I);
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
  EMessage Type;
  TArray<uint8> Payload;
  if (!Server.Receive(Type, Payload)) {
    return;
  }
  const bool bHandled = (Type == EMessage::Scene && LoadScene(Payload)) ||
                        (Type == EMessage::Render && Render(Payload));
  if (!bHandled) {
    UE_LOG(LogTemp, Error, TEXT("Invalid message of type %u"), static_cast<uint32>(Type));
    Server.Disconnect();
  }
}

bool ARendererGameMode::LoadScene(const TArray<uint8>& Payload) {
  TSharedPtr<FJsonObject> Scene;
  TArray<FSceneMesh> Meshes;
  if (!ParseScene(Payload, Scene, Meshes)) {
    return false;
  }

  if (SceneActor) {
    SceneActor->Destroy();
  }
  Geoms.Reset();
  Cameras.Reset();
  bFirstFrame = true;
  SceneActor = GetWorld()->SpawnActor<AActor>();
  SceneActor->SetRootComponent(NewObject<USceneComponent>(SceneActor));
  SceneActor->GetRootComponent()->RegisterComponent();

  for (const TSharedPtr<FJsonValue>& Geom : Scene->GetArrayField(TEXT("geoms"))) {
    if (!AddGeom(*Geom->AsObject(), Meshes)) {
      return false;
    }
  }
  for (const TSharedPtr<FJsonValue>& Camera : Scene->GetArrayField(TEXT("cameras"))) {
    if (!AddCamera(*Camera->AsObject())) {
      return false;
    }
  }
  UE_LOG(LogTemp, Display, TEXT("Loaded %d geoms and %d cameras"), Geoms.Num(), Cameras.Num());
  Server.Send(EMessage::SceneReady, {});
  return true;
}

bool ARendererGameMode::AddGeom(const FJsonObject& Geom, const TArray<FSceneMesh>& Meshes) {
  const int32 MeshIndex = Geom.GetIntegerField(TEXT("mesh"));
  const TArray<TSharedPtr<FJsonValue>>& Color = Geom.GetArrayField(TEXT("color"));
  if (!Meshes.IsValidIndex(MeshIndex) || Color.Num() != 3) {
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
  const FLinearColor Srgb(Color[0]->AsNumber(), Color[1]->AsNumber(), Color[2]->AsNumber());
  Instance->SetVectorParameterValue(TEXT("Color"),
                                    FLinearColor::FromSRGBColor(Srgb.ToFColor(false)));
  Component->SetMaterial(0, Instance);
  Geoms.Add(Component);
  return true;
}

bool ARendererGameMode::AddCamera(const FJsonObject& Camera) {
  const int32 Width = Camera.GetIntegerField(TEXT("width"));
  const int32 Height = Camera.GetIntegerField(TEXT("height"));
  if (Width < 1 || Height < 1 || Width > MaxImageSide || Height > MaxImageSide ||
      Cameras.Num() == MaxCameras) {
    return false;
  }
  const double HalfFovY = FMath::DegreesToRadians(Camera.GetNumberField(TEXT("fovy"))) / 2;

  USceneCaptureComponent2D* Capture = NewObject<USceneCaptureComponent2D>(SceneActor);
  Capture->SetupAttachment(SceneActor->GetRootComponent());
  Capture->bCaptureEveryFrame = false;
  Capture->bCaptureOnMovement = false;
  Capture->bAlwaysPersistRenderingState = true;  // Lumen needs history
  Capture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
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
  return true;
}

// Payload: uint64 frame number, double simulation time, then a pose per geom and per camera.
bool ARendererGameMode::Render(const TArray<uint8>& Payload) {
  const int32 PoseCount = Geoms.Num() + Cameras.Num();
  if (Payload.Num() != StampSize + PoseCount * PoseSize * static_cast<int32>(sizeof(float))) {
    return false;
  }
  TArray<float> Poses;
  Poses.SetNumUninitialized(PoseCount * PoseSize);
  FMemory::Memcpy(Poses.GetData(), Payload.GetData() + StampSize, Poses.Num() * sizeof(float));

  const float* Pose = Poses.GetData();
  for (UProceduralMeshComponent* Geom : Geoms) {
    Geom->SetWorldTransform(GeomTransform(Pose));
    Pose += PoseSize;
  }
  for (USceneCaptureComponent2D* Camera : Cameras) {
    Camera->SetWorldTransform(CameraTransform(Pose));
    Pose += PoseSize;
  }
  GetWorld()->SendAllEndOfFrameUpdates();

  Stamp = TArray<uint8>(Payload.GetData(), StampSize);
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
  for (USceneCaptureComponent2D* Camera : Cameras) {
    Camera->CaptureScene();
  }
#if WITH_EDITOR
  if (GShaderCompilingManager) {
    GShaderCompilingManager->FinishAllCompilation();
  }
#endif
  if (--RemainingWarmupTicks == 0 && !SendImages()) {
    Server.Disconnect();
  }
}

// Payload: the frame number and time from the request, then BGRA pixels per camera.
bool ARendererGameMode::SendImages() {
  TArray<uint8> Reply = Stamp;
  for (USceneCaptureComponent2D* Camera : Cameras) {
    Camera->CaptureScene();
  }
  for (USceneCaptureComponent2D* Camera : Cameras) {
    TArray<FColor> Pixels;
    if (!Camera->TextureTarget->GameThread_GetRenderTargetResource()->ReadPixels(Pixels)) {
      return false;
    }
    Reply.Append(reinterpret_cast<const uint8*>(Pixels.GetData()), Pixels.Num() * sizeof(FColor));
  }
  Server.Send(EMessage::Images, Reply);
  return true;
}
