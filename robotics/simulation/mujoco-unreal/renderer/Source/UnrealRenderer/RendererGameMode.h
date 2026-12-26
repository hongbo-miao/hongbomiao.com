#pragma once

#include "CapnProto.h"
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "RenderServer.h"
#include "RendererGameMode.generated.h"

class UProceduralMeshComponent;
class USceneCaptureComponent2D;
struct FSceneMesh;

// Draws the scene a client describes, at the poses the client sends. Runs no physics.
UCLASS()
class ARendererGameMode : public AGameModeBase {
  GENERATED_BODY()

 public:
  ARendererGameMode();
  void BeginPlay() override;
  void Tick(float DeltaSeconds) override;

 private:
  void SpawnLights();
  bool Handle(Message::Reader Message);
  bool LoadScene(Scene::Reader Scene);
  bool AddGeom(Geom::Reader Geom, const TArray<FSceneMesh>& Meshes);
  bool AddCamera(Camera::Reader Camera);
  void AddDepthCamera(USceneCaptureComponent2D* Camera);
  bool Render(Render::Reader Request);
  void WarmUp();
  void CaptureImages();
  bool SendImages();

  UPROPERTY()
  TObjectPtr<AActor> SceneActor;
  UPROPERTY()
  TArray<TObjectPtr<UProceduralMeshComponent>> Geoms;
  UPROPERTY()
  TArray<TObjectPtr<USceneCaptureComponent2D>> Cameras;
  // Per camera, null for a camera without depth
  UPROPERTY()
  TArray<TObjectPtr<USceneCaptureComponent2D>> DepthCameras;

  FRenderServer Server;
  uint64 Frame = 0;
  double Time = 0;
  bool bFirstFrame = false;
  int32 RemainingWarmupTicks = 0;
};
