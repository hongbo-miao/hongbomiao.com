// force timezone to UTC to allow tests to work regardless of local timezone
// generally used by snapshots, but can affect specific tests
process.env.TZ = 'UTC';

const grafanaJestConfig = require('./.config/jest.config');

module.exports = {
  // Jest configuration provided by Grafana scaffolding
  ...grafanaJestConfig,
  moduleNameMapper: {
    ...grafanaJestConfig.moduleNameMapper,
    // Jest cannot load the .mjs files of D3
    '^(d3-[^/]+)$': '<rootDir>/node_modules/$1/dist/$1.js',
  },
  transformIgnorePatterns: [],
};
