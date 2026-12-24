import http from 'http';
import terminus from '@godaddy/terminus';
import spdy from 'spdy';
import checkHealth from './checkHealth.js';

const createTerminus = (server: http.Server | spdy.Server): void => {
  terminus.createTerminus(server, {
    signals: ['SIGINT', 'SIGBREAK', 'SIGHUP', 'SIGTERM'],
    // Node.js runs as PID 1, where re-sending the signal does not stop it
    useExit0: true,
    healthChecks: {
      '/health': checkHealth,
      verbatim: true,
    },
  });
};

export default createTerminus;
