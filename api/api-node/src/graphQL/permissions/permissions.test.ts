import { graphql } from 'graphql';
import schema from '../schemas/schema.js';
import subscriptionSchema from '../schemas/subscriptionSchema.js';
import applyPermissions from './permissions.js';

describe.each([
  ['HTTP', schema],
  ['WebSocket', subscriptionSchema],
] as const)('%s permissions', (_, baseSchema) => {
  const guardedSchema = applyPermissions(baseSchema);
  const source = '{ fibonacci(n: 5) { ans } }';

  test('rejects unauthenticated queries', async () => {
    const result = await graphql({ schema: guardedSchema, source, contextValue: { myId: null } });
    expect(result.data?.fibonacci).toBeNull();
    expect(result.errors?.[0].message).toBe('Not Authorised!');
  });

  test('allows authenticated queries', async () => {
    const result = await graphql({ schema: guardedSchema, source, contextValue: { myId: '1' } });
    expect(result.errors).toBeUndefined();
    expect(result.data).toEqual({ fibonacci: { ans: 8 } });
  });
});
