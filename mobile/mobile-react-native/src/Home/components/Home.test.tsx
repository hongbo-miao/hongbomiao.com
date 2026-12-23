import { render } from '@testing-library/react-native';
import { ApplicationProvider } from '@ui-kitten/components';
import * as eva from '@ui-kitten/eva';
import HmHome from './Home';

describe('<HmHome />', () => {
  test('Home', async () => {
    const { getByTestId, toJSON } = await render(
      <ApplicationProvider {...eva} theme={eva.light}>
        <HmHome />
      </ApplicationProvider>,
    );
    expect(getByTestId('bio').props.children).toBe('Making magic happen');
    expect(toJSON()).toMatchSnapshot();
  });
});
