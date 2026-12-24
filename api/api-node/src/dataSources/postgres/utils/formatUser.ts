import GraphQLUser from '../../../graphQL/types/GraphQLUser.js';
import PostgresUser from '../types/PostgresUser.js';

const formatUser = (user: PostgresUser): GraphQLUser | null => {
  if (user == null) return null;

  const { id, first_name: firstName, last_name: lastName, bio } = user;
  return {
    id,
    name: `${firstName} ${lastName}`,
    firstName,
    lastName,
    bio,
  };
};

export default formatUser;
