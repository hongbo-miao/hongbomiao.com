import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { PanelProps } from '@grafana/data';
import { SimpleOptions } from 'types';
import HmPanel from './HmPanel';

describe('HmPanel', () => {
  it('should show options and count clicks', () => {
    const props = {
      options: { text: 'Hello', showSeriesCount: true, seriesCountSize: 'sm' },
      data: { series: [{}, {}] },
      width: 100,
      height: 100,
    } as unknown as PanelProps<SimpleOptions>;
    render(<HmPanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Increase counter' }));

    expect(screen.getByText('Text option value: Hello')).toBeTruthy();
    expect(screen.getByText('Number of series: 2')).toBeTruthy();
    expect(screen.getByText('1')).toBeTruthy();
  });
});
