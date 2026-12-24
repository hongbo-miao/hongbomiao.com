import formatUser from './formatUser.js';

describe('formatUser', () => {
  test('leaves out the email and password', () => {
    const user = {
      id: '1',
      email: 'jane@example.com',
      password: 'hash',
      first_name: 'Jane',
      last_name: 'Doe',
      bio: null,
      created_at: new Date(0),
      last_login: null,
    };
    expect(formatUser(user)).toEqual({ id: '1', name: 'Jane Doe', firstName: 'Jane', lastName: 'Doe', bio: null });
  });
});
