import type { GraphQLSchema } from 'graphql';
import { guard, rule } from 'graphql-guard';
import isDevelopment from '../../shared/utils/isDevelopment.js';

const isAuthenticated = rule()(async (parentValue, args, context) => {
  const { myId } = context;
  return myId != null;
});

const applyPermissions = (schema: GraphQLSchema): GraphQLSchema =>
  guard(
    schema,
    {
      Query: {
        fibonacci: isAuthenticated,
        user: isAuthenticated,
        users: isAuthenticated,
        planet: isAuthenticated,
        planets: isAuthenticated,
        starship: isAuthenticated,
        starships: isAuthenticated,
      },
      Mutation: {
        updateName: isAuthenticated,
        uploadFile: isAuthenticated,
      },
    },
    { debug: isDevelopment() },
  );

export default applyPermissions;
