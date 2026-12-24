import config from '../../config.js';
import getMe from './getMe.js';

describe('getMe', () => {
  test('returns the seed user without a database', () => {
    const { email, firstName, lastName, bio } = config.seedUser;
    expect(getMe()).toEqual({ name: `${firstName} ${lastName}`, firstName, lastName, email, bio });
  });
});
