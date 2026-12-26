#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "RenderServer.h"
#include "RendererGameMode.generated.h"

class FJsonObject;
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
  bool LoadScene(const TArray<uint8>& Payload);
  bool AddGeom(const FJsonObject& Geom, const TArray<FSceneMesh>& Meshes);
  bool AddCamera(const FJsonObject& Camera);
  bool Render(const TArray<uint8>& Payload);
  void WarmUp();
  bool SendImages();

  UPROPERTY()
  TObjectPtr<AActor> SceneActor;
  UPROPERTY()
  TArray<TObjectPtr<UProceduralMeshComponent>> Geoms;
  UPROPERTY()
  TArray<TObjectPtr<USceneCaptureComponent2D>> Cameras;

  FRenderServer Server;
  TArray<uint8> Stamp;  // frame number and time of the current state
  bool bFirstFrame = false;
  int32 RemainingWarmupTicks = 0;
};
