import config from '../../config.js';
import GraphQLMe from '../types/GraphQLMe.js';

const getMe = (): GraphQLMe => {
  const { email, firstName, lastName, bio } = config.seedUser;
  return {
    name: `${firstName} ${lastName}`,
    firstName,
    lastName,
    email,
    bio: bio ?? null,
  };
};

export default getMe;
