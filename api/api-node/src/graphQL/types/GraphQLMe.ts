import GraphQLUser from './GraphQLUser.js';

type GraphQLMe = Omit<GraphQLUser, 'id'> & {
  email: string;
};

export default GraphQLMe;
