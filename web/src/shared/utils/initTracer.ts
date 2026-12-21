import { context, propagation, trace } from '@opentelemetry/api';
import { CompositePropagator, W3CBaggagePropagator, W3CTraceContextPropagator } from '@opentelemetry/core';
import { OTLPTraceExporter } from '@opentelemetry/exporter-trace-otlp-http';
import { registerInstrumentations } from '@opentelemetry/instrumentation';
import { DocumentLoadInstrumentation } from '@opentelemetry/instrumentation-document-load';
import { XMLHttpRequestInstrumentation } from '@opentelemetry/instrumentation-xml-http-request';
import { resourceFromAttributes } from '@opentelemetry/resources';
import { BatchSpanProcessor, ConsoleSpanExporter, StackContextManager, TracerProvider } from '@opentelemetry/sdk-trace';
import { ATTR_SERVICE_NAME } from '@opentelemetry/semantic-conventions';
import config from '@/config';
import isDevelopment from '@/shared/utils/isDevelopment';
import isProduction from '@/shared/utils/isProduction';

const initTracer = (): void => {
  const spanProcessors = [];

  if (isDevelopment()) {
    spanProcessors.push(
      new BatchSpanProcessor({ exporter: new ConsoleSpanExporter() }),
      new BatchSpanProcessor({ exporter: new OTLPTraceExporter() }),
    );
  }

  if (isProduction()) {
    const { token, traceUrl } = config.lightstep;
    spanProcessors.push(
      new BatchSpanProcessor({
        exporter: new OTLPTraceExporter({
          url: traceUrl,
          headers: {
            'Lightstep-Access-Token': token,
          },
        }),
      }),
    );
  }

  const tracerProvider = new TracerProvider({
    resource: resourceFromAttributes({
      [ATTR_SERVICE_NAME]: 'hm-web-trace-service',
    }),
    spanProcessors,
  });

  context.setGlobalContextManager(new StackContextManager().enable());
  propagation.setGlobalPropagator(
    new CompositePropagator({
      propagators: [new W3CTraceContextPropagator(), new W3CBaggagePropagator()],
    }),
  );
  trace.setGlobalTracerProvider(tracerProvider);

  registerInstrumentations({
    instrumentations: [new DocumentLoadInstrumentation(), new XMLHttpRequestInstrumentation()],
  });
};

initTracer();
