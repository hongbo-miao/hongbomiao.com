package main

import (
	"github.com/gin-contrib/logger"
	"github.com/gin-gonic/gin"
	"github.com/hongbo-miao/lab/api/api-go/config-loader/internal/controllers"
	"github.com/hongbo-miao/lab/api/api-go/config-loader/internal/handlers"
	"github.com/hongbo-miao/lab/api/api-go/config-loader/internal/utils"
	"github.com/rs/zerolog/log"
	"go.elastic.co/apm/module/apmgin/v2"
)

func main() {
	utils.InitLogger()
	config := utils.GetConfig()
	log.Info().
		Str("AppEnv", config.AppEnv).
		Str("Port", config.Port).
		Str("ShouldEnableServerTLS", config.ShouldEnableServerTLS).
		Str("ConfigLoaderCertPath", config.ConfigLoaderCertPath).
		Str("ConfigLoaderKeyPath", config.ConfigLoaderKeyPath).
		Str("OPALAuthPublicKeyPath", config.OPALAuthPublicKeyPath).
		Str("PostgresHost", config.PostgresHost).
		Str("PostgresPort", config.PostgresPort).
		Str("PostgresDB", config.PostgresDB).
		Str("PostgresUser", config.PostgresUser).
		Msg("main")

	pg := utils.InitPostgres(
		config.PostgresHost,
		config.PostgresPort,
		config.PostgresDB,
		config.PostgresUser,
		config.PostgresPassword)
	defer pg.Close()

	r := gin.New()
	r.Use(apmgin.Middleware(r))
	r.Use(logger.SetLogger())
	r.GET("/", controllers.Health)
	r.GET("/metrics", handlers.PrometheusHandler())
	r.GET("/config", controllers.Config(pg))
	r.POST("/opa-db-cdc", controllers.OPADBCDC(pg))
	if config.ShouldEnableServerTLS == "true" {
		err := r.RunTLS(":"+config.Port, config.ConfigLoaderCertPath, config.ConfigLoaderKeyPath)
		if err != nil {
			log.Error().Err(err).Msg("r.RunTLS")
		}
	} else {
		err := r.Run(":" + config.Port)
		if err != nil {
			log.Error().Err(err).Msg("r.Run")
		}
	}
}
